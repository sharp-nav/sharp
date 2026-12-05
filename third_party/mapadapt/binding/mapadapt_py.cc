// Python binding around the unmodified MAP-ADAPT integrator (voxblox with
// semantic and geometric subvoxels). It integrates one frame at a time, the
// same call the MAP-ADAPT ROS server makes per point cloud, and exposes the
// map to the navigation pipeline in two ways: memory counts and a flat export
// of the voxels at the level the MAP-ADAPT mesher would read.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include <voxblox/core/tsdf_map.h>
#include <voxblox/integrator/tsdf_integrator.h>

namespace py = pybind11;
using namespace voxblox;

class MapAdapt {
 public:
  MapAdapt(float voxel_size, int voxels_per_side, float truncation_distance,
           bool adaptive_mapping, int ratio_middle, int ratio_small,
           std::vector<uint32_t> small_semantic,
           std::vector<uint32_t> large_semantic,
           std::vector<float> geo_thresholds, std::string method,
           int integrator_threads, float max_ray_length_m,
           float min_ray_length_m, int max_consecutive_ray_collisions,
           bool voxel_carving_enabled, bool allow_clear,
           bool use_const_weight, std::string semantic_update_method,
           bool fuse_semantic_for_subvoxel)
      : adaptive_mapping_(adaptive_mapping) {
    TsdfMap::Config map_config;
    map_config.tsdf_voxel_size = voxel_size;
    map_config.tsdf_voxels_per_side = voxels_per_side;
    map_.reset(new TsdfMap(map_config));

    TsdfIntegratorBase::Config ic;
    ic.default_truncation_distance = truncation_distance;
    ic.voxel_carving_enabled = voxel_carving_enabled;
    ic.allow_clear = allow_clear;
    ic.use_const_weight = use_const_weight;
    ic.max_ray_length_m = max_ray_length_m;
    ic.min_ray_length_m = min_ray_length_m;
    ic.max_consecutive_ray_collisions = max_consecutive_ray_collisions;
    if (integrator_threads > 0) ic.integrator_threads = integrator_threads;

    Layer<TsdfVoxel>* layer = map_->getTsdfLayerPtr();
    if (method == "fast") {
      integrator_.reset(new FastTsdfIntegrator(ic, layer));
    } else if (method == "merged") {
      integrator_.reset(new MergedTsdfIntegrator(ic, layer));
    } else {
      integrator_.reset(new SimpleTsdfIntegrator(ic, layer));
    }
    integrator_->small_semantic = small_semantic;
    integrator_->large_semantic = large_semantic;
    integrator_->geo_thresholds = geo_thresholds;
    integrator_->adaptive_mapping = adaptive_mapping;
    integrator_->adaptive_ratio_small = ratio_small;
    integrator_->adaptive_ratio_middle = ratio_middle;
    integrator_->semantic_update_method = semantic_update_method;
    integrator_->fuse_semantic_for_subvoxel = fuse_semantic_for_subvoxel;
    ratio_small_ = ratio_small;
    ratio_middle_ = ratio_middle;
  }

  void reset() {
    map_->getTsdfLayerPtr()->removeAllBlocks();
    frames_refused_ = 0;
  }

  // points_C: (N,3) in the camera frame [m]; T_G_C: (4,4) camera to world.
  // mode: "geo_semantic", "semantic", "geo" or "plain", the four branches of
  // the MAP-ADAPT server.
  // Returns false when the frame was refused by the budget (map unchanged).
  // budget_bytes > 0 bounds the MAP-ADAPT byte count (memory()["bytes_mapadapt"]):
  // a copy of the map is kept before the frame, and if the frame takes the count
  // above the budget the copy is restored, so the whole frame is refused.
  bool integrate(py::array_t<float, py::array::c_style | py::array::forcecast> points_C,
                 py::array_t<float, py::array::c_style | py::array::forcecast> T_G_C,
                 py::array_t<uint8_t, py::array::c_style | py::array::forcecast> colors,
                 py::array_t<float, py::array::c_style | py::array::forcecast> geo,
                 py::array_t<uint32_t, py::array::c_style | py::array::forcecast> labels,
                 py::array_t<uint32_t, py::array::c_style | py::array::forcecast> probs,
                 const std::string& mode, double budget_bytes) {
    const ssize_t n = points_C.shape(0);
    auto p = points_C.unchecked<2>();
    auto c = colors.unchecked<2>();
    auto t = T_G_C.unchecked<2>();

    Pointcloud cloud(n);
    Colors cols(n);
    for (ssize_t i = 0; i < n; ++i) {
      cloud[i] = Point(p(i, 0), p(i, 1), p(i, 2));
      cols[i] = Color(c(i, 0), c(i, 1), c(i, 2));
    }
    Transformation::TransformationMatrix m;
    for (int r = 0; r < 4; ++r)
      for (int k = 0; k < 4; ++k) m(r, k) = t(r, k);
    const Transformation T(m);

    std::vector<float> g;
    std::vector<uint32_t> lab, pr;
    if (mode == "geo_semantic" || mode == "geo") {
      auto gv = geo.unchecked<1>();
      g.assign(gv.data(0), gv.data(0) + n);
    }
    if (mode == "geo_semantic" || mode == "semantic") {
      auto lv = labels.unchecked<1>();
      auto pv = probs.unchecked<1>();
      lab.assign(lv.data(0), lv.data(0) + n);
      pr.assign(pv.data(0), pv.data(0) + n);
    }

    py::gil_scoped_release release;
    std::shared_ptr<Layer<TsdfVoxel>> snapshot;
    if (budget_bytes > 0.0) {
      snapshot = std::make_shared<Layer<TsdfVoxel>>(map_->getTsdfLayer());
    }
    if (mode == "geo_semantic") {
      integrator_->integratePointcloudGeoSemantic(T, cloud, cols, g, lab, pr,
                                                  false);
    } else if (mode == "semantic") {
      integrator_->integratePointCloudSemanticProbability(T, cloud, cols, lab,
                                                          pr, false);
    } else if (mode == "geo") {
      integrator_->integratePointcloudGeoComplexity(T, cloud, cols, g, false);
    } else {
      integrator_->integratePointCloud(T, cloud, cols, false);
    }
    if (budget_bytes > 0.0 && static_cast<double>(bytesMapAdapt()) > budget_bytes) {
      map_.reset(new TsdfMap(snapshot));
      integrator_->setLayer(map_->getTsdfLayerPtr());
      ++frames_refused_;
      return false;
    }
    return true;
  }

  py::dict guard_stats() const {
    py::dict d;
    d["frames_refused"] = frames_refused_;
    return d;
  }

  // Memory counts.
  //   bytes_mapadapt: the MAP-ADAPT server's own formula
  //     (VoxelServer::outputMemoryRunningTimeToTxt), copied term by term.
  //     The server counts a copy of every voxel, and a copied vector holds
  //     exactly its elements, so its label terms are size(), not the capacity
  //     of the live vectors; the count here reads size() to give the same bytes.
  //   n_allocated: every voxel held in memory, all voxels of every allocated
  //     block plus every element of every allocated child array (parents are
  //     counted in the block, children on top).
  //   n_observed: the same voxels restricted to weight > min_weight.
  py::dict memory(float min_weight) const {
    const Layer<TsdfVoxel>& layer = map_->getTsdfLayer();
    size_t size = 0u;
    size += sizeof(layer.voxel_size());
    size += sizeof(layer.voxels_per_side());
    size += sizeof(layer.block_size());
    size += sizeof(layer.block_size_inv());

    size_t n_blocks = 0, n_base = 0, n_base_obs = 0;
    size_t n_mid = 0, n_mid_obs = 0, n_small = 0, n_small_obs = 0;
    size_t n_mid_arrays = 0, n_small_arrays = 0;

    BlockIndexList blocks;
    layer.getAllAllocatedBlocks(&blocks);
    for (const BlockIndex& bi : blocks) {
      Block<TsdfVoxel>::ConstPtr block = layer.getBlockPtrByIndex(bi);
      ++n_blocks;
      size += sizeof(block->voxels_per_side());
      size += sizeof(block->voxel_size());
      size += sizeof(block->origin());
      size += sizeof(block->num_voxels());
      size += sizeof(block->voxel_size_inv());
      size += sizeof(block->block_size());
      size += sizeof(block->has_data());
      size += sizeof(block->updated());
      for (size_t li = 0; li < block->num_voxels(); ++li) {
        const TsdfVoxel& voxel = block->getVoxelByLinearIndex(li);
        ++n_base;
        if (voxel.weight > min_weight) ++n_base_obs;
        size += sizeof(voxel.distance);
        size += sizeof(voxel.weight);
        size += sizeof(voxel.color);
        if (voxel.labels.size() > 0) {
          size += voxel.labels.size() * sizeof(voxel.labels[0]);
          size += voxel.labels.size() * sizeof(voxel.probabilities[0]);
        }
        size += sizeof(voxel.rest_probabilities);
        if (adaptive_mapping_) {
          size += 6u;
          size += 6u;
          if (!voxel.child_voxels_small.empty()) ++n_mid_arrays;
          for (const TsdfSubVoxel& s : voxel.child_voxels_small) {
            ++n_mid;
            if (s.weight > min_weight) ++n_mid_obs;
            size += sizeof(s.distance) + sizeof(s.weight) + sizeof(s.color);
            if (s.labels.size() > 0) {
              size += s.labels.size() * sizeof(s.labels[0]);
              size += s.labels.size() * sizeof(s.probabilities[0]);
            }
            size += sizeof(s.rest_probabilities);
          }
          if (!voxel.child_voxels_queried.empty()) ++n_small_arrays;
          for (const TsdfSubVoxel& s : voxel.child_voxels_queried) {
            ++n_small;
            if (s.weight > min_weight) ++n_small_obs;
            size += sizeof(s.distance) + sizeof(s.weight) + sizeof(s.color);
            if (s.labels.size() > 0) {
              size += s.labels.size() * sizeof(s.labels[0]);
              size += s.labels.size() * sizeof(s.probabilities[0]);
            }
            size += sizeof(s.rest_probabilities);
          }
        }
      }
    }
    py::dict d;
    d["bytes_mapadapt"] = size;
    d["n_blocks"] = n_blocks;
    d["n_base"] = n_base;
    d["n_base_observed"] = n_base_obs;
    d["n_middle"] = n_mid;
    d["n_middle_observed"] = n_mid_obs;
    d["n_small"] = n_small;
    d["n_small_observed"] = n_small_obs;
    d["n_middle_arrays"] = n_mid_arrays;
    d["n_small_arrays"] = n_small_arrays;
    d["n_allocated"] = n_base + n_mid + n_small;
    d["n_observed"] = n_base_obs + n_mid_obs + n_small_obs;
    return d;
  }

  // The MAP-ADAPT byte count of memory(), without the voxel counts.
  size_t bytesMapAdapt() const {
    const Layer<TsdfVoxel>& layer = map_->getTsdfLayer();
    size_t size = sizeof(layer.voxel_size()) + sizeof(layer.voxels_per_side()) +
                  sizeof(layer.block_size()) + sizeof(layer.block_size_inv());
    BlockIndexList blocks;
    layer.getAllAllocatedBlocks(&blocks);
    for (const BlockIndex& bi : blocks) {
      Block<TsdfVoxel>::ConstPtr block = layer.getBlockPtrByIndex(bi);
      size += sizeof(block->voxels_per_side()) + sizeof(block->voxel_size()) +
              sizeof(block->origin()) + sizeof(block->num_voxels()) +
              sizeof(block->voxel_size_inv()) + sizeof(block->block_size()) +
              sizeof(block->has_data()) + sizeof(block->updated());
      for (size_t li = 0; li < block->num_voxels(); ++li) {
        const TsdfVoxel& voxel = block->getVoxelByLinearIndex(li);
        size += sizeof(voxel.distance) + sizeof(voxel.weight) + sizeof(voxel.color) +
                sizeof(voxel.rest_probabilities);
        if (voxel.labels.size() > 0)
          size += voxel.labels.size() *
                  (sizeof(voxel.labels[0]) + sizeof(voxel.probabilities[0]));
        if (!adaptive_mapping_) continue;
        size += 12u;
        for (const auto* ch : {&voxel.child_voxels_small, &voxel.child_voxels_queried})
          for (const TsdfSubVoxel& sv : *ch) {
            size += sizeof(sv.distance) + sizeof(sv.weight) + sizeof(sv.color) +
                    sizeof(sv.rest_probabilities);
            if (sv.labels.size() > 0)
              size += sv.labels.size() *
                      (sizeof(sv.labels[0]) + sizeof(sv.probabilities[0]));
          }
      }
    }
    return size;
  }

  // Flat export of the voxels the MAP-ADAPT mesher would read. For every base
  // voxel the level is the finest one whose child array holds at least one
  // voxel with weight > min_weight (MeshIntegrator::ifAllSubVoxelInvalid);
  // at that level only voxels with weight > min_weight are returned.
  // Returns centers (M,3) [m], size (M,) [m], level (M,) 0=small 1=middle
  // 2=base, distance (M,), weight (M,). With with_labels a sixth array (M,)
  // holds every voxel's most likely label, the one with the highest
  // probability, as the MAP-ADAPT mesher reads it (getColorIfValidSemantic);
  // 0 for a voxel without labels.
  py::tuple export_voxels(float min_weight, bool with_labels) const {
    const Layer<TsdfVoxel>& layer = map_->getTsdfLayer();
    const float vs = layer.voxel_size();
    std::vector<float> xyz, sz, dist, w;
    std::vector<uint8_t> lev;
    std::vector<uint32_t> lab;
    BlockIndexList blocks;
    layer.getAllAllocatedBlocks(&blocks);
    auto most_likely = [](const Semantics& labels,
                          const SemanticProbabilities& probs) -> uint32_t {
      if (labels.empty()) return 0u;
      return labels[std::distance(
          probs.begin(), std::max_element(probs.begin(), probs.end()))];
    };
    auto push = [&](const Point& ctr, float s, uint8_t l, float d, float ww,
                    uint32_t lb) {
      xyz.push_back(ctr.x());
      xyz.push_back(ctr.y());
      xyz.push_back(ctr.z());
      sz.push_back(s);
      lev.push_back(l);
      dist.push_back(d);
      w.push_back(ww);
      lab.push_back(lb);
    };
    auto any_valid = [&](const std::vector<TsdfSubVoxel>& v) {
      for (const TsdfSubVoxel& s : v)
        if (s.weight > min_weight) return true;
      return false;
    };
    for (const BlockIndex& bi : blocks) {
      Block<TsdfVoxel>::ConstPtr block = layer.getBlockPtrByIndex(bi);
      for (size_t li = 0; li < block->num_voxels(); ++li) {
        const TsdfVoxel& voxel = block->getVoxelByLinearIndex(li);
        const Point center = block->computeCoordinatesFromLinearIndex(li);
        const Point corner = center - Point::Constant(0.5f * vs);
        const std::vector<TsdfSubVoxel>* children = nullptr;
        int r = 1;
        uint8_t l = 2;
        if (adaptive_mapping_ && any_valid(voxel.child_voxels_queried)) {
          children = &voxel.child_voxels_queried;
          r = ratio_small_;
          l = 0;
        } else if (adaptive_mapping_ && any_valid(voxel.child_voxels_small)) {
          children = &voxel.child_voxels_small;
          r = ratio_middle_;
          l = 1;
        }
        if (children == nullptr) {
          if (voxel.weight > min_weight)
            push(center, vs, 2, voxel.distance, voxel.weight,
                 most_likely(voxel.labels, voxel.probabilities));
          continue;
        }
        const float cs = vs / r;
        for (int z = 0; z < r; ++z)
          for (int y = 0; y < r; ++y)
            for (int x = 0; x < r; ++x) {
              const TsdfSubVoxel& s = (*children)[x + r * y + r * r * z];
              if (s.weight <= min_weight) continue;
              const Point ctr = corner + Point((x + 0.5f) * cs, (y + 0.5f) * cs,
                                               (z + 0.5f) * cs);
              push(ctr, cs, l, s.distance, s.weight,
                   most_likely(s.labels, s.probabilities));
            }
      }
    }
    const ssize_t m = static_cast<ssize_t>(sz.size());
    py::array_t<float> a_xyz({m, static_cast<ssize_t>(3)});
    std::copy(xyz.begin(), xyz.end(), a_xyz.mutable_data());
    auto mk = [](const auto& v) {
      using T = typename std::decay_t<decltype(v)>::value_type;
      py::array_t<T> a(static_cast<ssize_t>(v.size()));
      std::copy(v.begin(), v.end(), a.mutable_data());
      return a;
    };
    if (with_labels)
      return py::make_tuple(a_xyz, mk(sz), mk(lev), mk(dist), mk(w), mk(lab));
    return py::make_tuple(a_xyz, mk(sz), mk(lev), mk(dist), mk(w));
  }

 private:
  std::shared_ptr<TsdfMap> map_;
  std::unique_ptr<TsdfIntegratorBase> integrator_;
  bool adaptive_mapping_;
  int ratio_small_ = 8;
  int ratio_middle_ = 2;
  size_t frames_refused_ = 0;
};

PYBIND11_MODULE(mapadapt_py, m) {
  py::class_<MapAdapt>(m, "MapAdapt")
      .def(py::init<float, int, float, bool, int, int, std::vector<uint32_t>,
                    std::vector<uint32_t>, std::vector<float>, std::string, int,
                    float, float, int, bool, bool, bool, std::string, bool>(),
           py::arg("voxel_size"), py::arg("voxels_per_side") = 16,
           py::arg("truncation_distance") = 0.2f,
           py::arg("adaptive_mapping") = true, py::arg("ratio_middle") = 2,
           py::arg("ratio_small") = 8,
           py::arg("small_semantic") = std::vector<uint32_t>{},
           py::arg("large_semantic") = std::vector<uint32_t>{},
           py::arg("geo_thresholds") = std::vector<float>{0.05f, 0.1f},
           py::arg("method") = "fast", py::arg("integrator_threads") = 1,
           py::arg("max_ray_length_m") = 10.0f,
           py::arg("min_ray_length_m") = 0.0f,
           py::arg("max_consecutive_ray_collisions") = 3,
           py::arg("voxel_carving_enabled") = false,
           py::arg("allow_clear") = false, py::arg("use_const_weight") = false,
           py::arg("semantic_update_method") = "bayesian",
           py::arg("fuse_semantic_for_subvoxel") = true)
      .def("reset", &MapAdapt::reset)
      .def("integrate", &MapAdapt::integrate, py::arg("points_C"),
           py::arg("T_G_C"), py::arg("colors"), py::arg("geo"),
           py::arg("labels"), py::arg("probs"), py::arg("mode"),
           py::arg("budget_bytes") = 0.0)
      .def("guard_stats", &MapAdapt::guard_stats)
      .def("bytes_mapadapt", &MapAdapt::bytesMapAdapt)
      .def("memory", &MapAdapt::memory, py::arg("min_weight") = 1e-4f)
      .def("export_voxels", &MapAdapt::export_voxels,
           py::arg("min_weight") = 1e-4f, py::arg("with_labels") = false);
}
