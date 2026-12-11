#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#ifndef TASK1_ROOT
#define TASK1_ROOT "."
#endif

namespace fs = std::filesystem;

namespace {

struct Shape {
    std::vector<cv::Point> contour;
    cv::Rect bounds;
    double area{};
};

cv::Mat source;
std::vector<Shape> shapes;
int minimumArea = 1000;
int maximumArea = 60000;

cv::Mat render();

void onMinimumChanged(int value, void*) {
    minimumArea = std::min(value, maximumArea);
    cv::imshow("Contour area filter", render());
}

void onMaximumChanged(int value, void*) {
    maximumArea = std::max(value, minimumArea);
    cv::imshow("Contour area filter", render());
}

cv::Mat render() {
    constexpr int headerHeight = 58;
    cv::Mat result;
    cv::copyMakeBorder(source, result, headerHeight, 0, 0, 0,
                       cv::BORDER_CONSTANT, cv::Scalar(245, 245, 245));

    for (const Shape& shape : shapes) {
        if (shape.area < minimumArea || shape.area > maximumArea) {
            continue;
        }

        std::vector<std::vector<cv::Point>> oneContour{shape.contour};
        cv::drawContours(result, oneContour, -1, cv::Scalar(0, 0, 220), 2,
                         cv::LINE_AA, cv::noArray(), INT_MAX, cv::Point(0, headerHeight));

        const std::string label = std::to_string(cvRound(shape.area));
        const double fontScale =
            std::clamp(shape.bounds.width / 160.0, 0.38, 0.72);
        int baseline = 0;
        const cv::Size textSize = cv::getTextSize(
            label, cv::FONT_HERSHEY_SIMPLEX, fontScale, 1, &baseline);

        int labelX = shape.bounds.x;
        int labelY = shape.bounds.y + headerHeight - 5;
        if (labelY - textSize.height < headerHeight) {
            labelY = shape.bounds.y + headerHeight + textSize.height + 5;
        }
        labelX = std::clamp(labelX, 2, std::max(2, result.cols - textSize.width - 4));

        cv::rectangle(result,
                      cv::Rect(labelX - 2, labelY - textSize.height - 2,
                               textSize.width + 4, textSize.height + baseline + 4),
                      cv::Scalar(255, 255, 255), cv::FILLED);
        cv::putText(result, label, cv::Point(labelX, labelY),
                    cv::FONT_HERSHEY_SIMPLEX, fontScale, cv::Scalar(20, 20, 20),
                    1, cv::LINE_AA);
    }

    const std::string range =
        "Contour area: " + std::to_string(minimumArea) + " - " +
        std::to_string(maximumArea) + " px^2    Press q to save and quit";
    cv::putText(result, range, cv::Point(16, 39), cv::FONT_HERSHEY_SIMPLEX,
                0.68, cv::Scalar(25, 25, 25), 2, cv::LINE_AA);
    return result;
}

}  // namespace

int main(int argc, char** argv) {
    const fs::path taskRoot =
        argc > 1 && std::string(argv[1]) != "--batch"
            ? fs::path(argv[1])
            : fs::path(TASK1_ROOT);
    const fs::path inputPath = taskRoot / "input" / "shapes.png";
    const fs::path outputPath = taskRoot / "output" / "part2_contour_area.png";

    source = cv::imread(inputPath.string(), cv::IMREAD_COLOR);
    if (source.empty()) {
        std::cerr << "Cannot read image: " << inputPath << '\n';
        return 1;
    }

    cv::Mat gray;
    cv::cvtColor(source, gray, cv::COLOR_BGR2GRAY);
    cv::Mat mask;
    cv::threshold(gray, mask, 245, 255, cv::THRESH_BINARY_INV);
    const cv::Mat kernel =
        cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    for (const auto& contour : contours) {
        const double area = cv::contourArea(contour);
        if (area < 80.0) {
            continue;
        }
        shapes.push_back({contour, cv::boundingRect(contour), area});
    }

    const bool batch =
        argc > 1 && std::string(argv[1]) == "--batch" ||
        argc > 2 && std::string(argv[2]) == "--batch";

    fs::create_directories(outputPath.parent_path());
    if (!batch) {
        cv::namedWindow("Contour area filter", cv::WINDOW_NORMAL);
        cv::createTrackbar("Minimum area", "Contour area filter", &minimumArea,
                           100000, onMinimumChanged);
        cv::createTrackbar("Maximum area", "Contour area filter", &maximumArea,
                           100000, onMaximumChanged);
        cv::imshow("Contour area filter", render());

        while (true) {
            const int key = cv::waitKey(30);
            if (key == 'q' || key == 'Q' || key == 27) {
                break;
            }
            const int windowStatus =
                cv::getWindowProperty("Contour area filter", cv::WND_PROP_VISIBLE);
            if (windowStatus < 0) {
                break;
            }
        }

        cv::imwrite(outputPath.string(), render());
    } else {
        cv::imwrite(outputPath.string(), render());
        cv::destroyAllWindows();
    }

    std::cout << "Measured " << shapes.size() << " shapes. Saved "
              << outputPath << '\n';
    return 0;
}
