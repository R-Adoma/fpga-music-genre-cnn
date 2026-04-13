This folder includes the baseline float checkpoint:

- `genre_cnn_hw.pth`

The final exported `.mem` weights in `../mem/` correspond to the later hardware-evaluation state of the project.

The intermediate `genre_cnn_hw_qat.pth` checkpoint was not preserved in this working copy, so:

- training can still be reproduced from code
- the bundled `.mem` files remain the main published hardware artifact
- rerunning `03_export_weights.py` without adding `genre_cnn_hw_qat.pth` will fall back to the baseline checkpoint and print a warning
