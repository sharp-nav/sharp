#!/bin/bash
set -e

usage() {
    echo "Usage: $0 -i <input_folder> -o <output_file> [-r <framerate>]"
    exit 1
}

FRAMERATE=7
while getopts "i:o:r:" opt; do
    case $opt in
        i) INPUT="$OPTARG" ;;
        o) OUTPUT="$OPTARG" ;;
        r) FRAMERATE="$OPTARG" ;;
        *) usage ;;
    esac
done

[ -z "$INPUT" ] || [ -z "$OUTPUT" ] && usage

TMPFILE=$(mktemp /tmp/frames_XXXXXX.txt)
trap "rm -f $TMPFILE" EXIT

DURATION=$(echo "scale=6; 1/$FRAMERATE" | bc | sed 's/^\./0./')
ls "$(realpath "$INPUT")"/*.jpg | sort -V | awk -v d="$DURATION" '{print "file \x27" $0 "\x27\nduration " d}' > "$TMPFILE"

ffmpeg \
    -f concat -safe 0 \
    -i "$TMPFILE" \
    -r "$FRAMERATE" \
    -vf "pad=ceil(iw/2)*2:ceil(ih/2)*2" \
    -c:v libx264 -pix_fmt yuv420p \
    "$OUTPUT"
