#include "../yolo26.h"
#include <iostream>

int main() {
    YOLO26 model;
    const cv::Size cases[] = {
        {640, 359}, {640, 360}, {640, 639}, {640, 640},
        {1280, 718}, {1280, 720}
    };
    for (const auto &size : cases) {
        model.compute_padding(size.width, size.height);
        const auto result = model.preprocess(cv::Mat(size, CV_8UC3, cv::Scalar(32, 64, 128)));
        if (result.rows != 640 || result.cols != 640 || result.type() != CV_32FC3 ||
            !result.isContinuous()) {
            std::cerr << "Incorrect model tensor for " << size << ": "
                      << result.cols << "x" << result.rows << ", type=" << result.type() << "\n";
            return 1;
        }
    }
    return 0;
}
