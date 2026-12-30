#!/bin/bash
# encode.sh <frames dir> <audio.wav> <captions.srt> <out.mp4> <crf>
ffmpeg -hide_banner -loglevel error -y -framerate 30 -i "$1/%06d.jpg" -i "$2" -i "$3" -map 0:v -map 1:a -map 2:s -c:v libx264 -preset ${PRESET:-medium} -crf ${5:-19} ${X:-} -pix_fmt yuv420p -color_range tv -colorspace bt709 -color_primaries bt709 -color_trc bt709 -vf "scale=in_range=pc:out_range=tv:in_color_matrix=bt601:out_color_matrix=bt709" -c:a aac -b:a 192k -c:s mov_text -metadata:s:s:0 language=eng -metadata title="How a Red Blood Cell Builds Its Hemoglobin" -movflags +faststart -shortest "$4"
