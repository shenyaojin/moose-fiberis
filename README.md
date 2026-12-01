# Mariner MOOSE source archive

The Git bundle contains the two Mariner commits based on public MOOSE commit `a13a1f8073e437dd6f4ade126496dfc5e0b25aa5`. The archived local commit is `cfd691696fe8b4208bd1879ca6c01ee7970e2d89`. Its tracked source tree, including the libMesh and PETSc gitlinks, is `212fc9dadca3e616711f90cb84634b0597d047ab`.

From a checkout of this archive branch, run `bash restore-source.sh ../mariner-moose` to obtain the original local commit in a new directory. This method requires Git and read access to the public upstream repository. The `latest` snapshot uses the same source tree with the prior fibeRIS snapshot as its parent. The original `snapshot` branch retains the historical adjoint implementation.

The environment YAML inside the source tree is the historical export. The running CPU solver reported PETSc 3.24.5.
