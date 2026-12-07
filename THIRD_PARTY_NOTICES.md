# Third-party notices

DRTtools is licensed under the MIT license in `LICENSE`. The following
notices apply to bundled third-party code and to bundled data whose rights
differ from the software license.

## `import file samples/text files/LIB_data.txt`: experimental EIS data

The exact 4,534-byte file with SHA-256
`3c785174dc5d9ff46cb3de73fa37c793139f4c42fbd44f2e422bcc5dceecd082`
contains original experimental measurements made by the DRTtools repository
owner. On 10 August 2026, that rightsholder authorized inclusion and
redistribution of this exact file with DRTtools source and release packages.
This data authorization is separate from the software MIT license and does not
by itself grant unrelated reuse of the dataset outside DRTtools distributions.
See `import file samples/SAMPLE_DATA.md`.

## `src/HMC_exact.m`: hmc-tmg

Source: <https://github.com/aripakman/hmc-tmg/blob/master/HMC_exact.m>

Upstream project and license: <https://github.com/aripakman/hmc-tmg>

DRTtools modifications keep the upstream algorithm and target distribution.
They are local to DRTtools and are not attributed to the upstream author:
an equilibrated Cholesky factor in both the covariance and the precision
mode; an optional travel time drawn uniformly from (0, pi/2) for each
transition, independently of the state; incremental updates of the wall
distances along a trajectory; a
trajectory that ends outside the region, or exceeds a reflection cap, is
kept as a self-transition instead of being retried; each draw is checked in
physical coordinates; the initial state is not returned; failures raise
errors instead of returning NaN; no console output.

MIT License

Copyright (c) 2020 Ari Pakman

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
