# Letterbox regression

On a development host with OpenCV 4 headers/libraries, the preprocessing regression
can run without the MemryX accelerator, DFP or model weights:

```sh
c++ -std=c++17 tests/test_letterbox.cpp yolo26.cpp $(pkg-config --cflags --libs opencv4) -o /tmp/memx-letterbox-test
/tmp/memx-letterbox-test
```

It checks odd/even horizontal dimensions for an exact contiguous float32 640 x 640 x 3
tensor. This is a preprocessing test, not a hardware inference benchmark.
