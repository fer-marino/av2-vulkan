# Clips for benchmarks

`tears1080.obu`: 33 pictures of 1920x856 from the film *Tears of Steel*, scaled down and
encoded as AV2 with AVM v1.0.0 (`avmenc --cpu-used=9 --end-usage=q --qp=150
--tile-columns=1`). MD5 of the output of `avmdec --rawvideo`: a46d9919ec0e24f6e30daa7d97ad9663.

`tears4k.obu`: 17 pictures of 3840x1714 from the same scene, encoded in the same way but with
`--tile-columns=2 --tile-rows=1`. MD5 of the output: 6d7b0fccb22b4b8316d2f3a79a85be3c.

(CC) Blender Foundation | mango.blender.org, licensed under the
[Creative Commons Attribution 3.0](https://creativecommons.org/licenses/by/3.0/) license.
