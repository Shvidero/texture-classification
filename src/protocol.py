# Параметры, выбранные только на train и validation до запуска test

EXPERIMENT = "balanced_whi0.1_70_10/xl_span"
TRAIN = "c192 f192 c256 f256 c384 f384 c512 f512 r256 r384"
METHOD = "whi0.1"
C = 70.0
STEPS = 10
SIZES = ['f160', 'c256', 'c384', 'f640', 'f960']
MIRROR = ['f160', 'c256', 'c384', 'f640']
DESCRIPTION = "FP32, per-image mean of logits at " + ", ".join(SIZES) + ", horizontal flips for " + ", ".join(MIRROR)
