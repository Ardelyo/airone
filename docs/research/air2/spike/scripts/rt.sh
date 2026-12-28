#!/bin/bash
X=$1; f=$2; h=$(echo $f | md5sum | cut -c1-12)
$X pack 3 "$f" rt/$h.air && $X unpack rt/$h.air rt/$h.out && cmp -s "$f" rt/$h.out && echo OK || echo FAIL $f
rm -f rt/$h.*
