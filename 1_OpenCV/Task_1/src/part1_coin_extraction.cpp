#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#ifndef TASK1_ROOT
#define TASK1_ROOT "."
#endif

namespace fs = std::filesystem;

struct Coin {
    cv::Point2f center;
    float radius{};
};

int main(int argc, char** argv) {
    const fs::path taskRoot =
        argc > 1 ? fs::path(argv[1]) : fs::path(TASK1_ROOT);
    const fs::path inputPath = taskRoot / "input" / "coins.png";
    const fs::path outputDir = taskRoot / "output";

    cv::Mat image = cv::imread(inputPath.string(), cv::IMREAD_COLOR);
    if (image.empty()) {
        std::cerr << "Cannot read image: " << inputPath << '\n';
        return 1;
    }
    fs::create_directories(outputDir);
    for (const auto& entry : fs::directory_iterator(outputDir)) {
        const std::string filename = entry.path().filename().string();
        if (entry.is_regular_file() &&
            filename.rfind("part1_coin_", 0) == 0 &&
            entry.path().extension() == ".png") {
            fs::remove(entry.path());
        }
    }

    cv::Mat gray;
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray, gray, cv::Size(9, 9), 2.0);

    // The circular Hough transform is more reliable than a global brightness
    // threshold here: the dark rims of neighbouring coins are nearly as dark
    // as the background, while some bright coins have almost no visible rim.
    std::vector<cv::Vec3f> circles;
    cv::HoughCircles(gray, circles, cv::HOUGH_GRADIENT, 1.2, 55.0, 75.0, 22.0,
                     28, 58);

    std::vector<Coin> coins;
    for (const auto& circle : circles) {
        const cv::Point2f center(circle[0], circle[1]);
        const float radius = circle[2];
        const cv::Rect centerPatch(cvRound(center.x) - 5,
                                   cvRound(center.y) - 5, 11, 11);
        const cv::Rect imageBounds(0, 0, image.cols, image.rows);
        const cv::Rect clippedCenter = centerPatch & imageBounds;
        const double centerBrightness =
            clippedCenter.empty() ? 0.0 : cv::mean(gray(clippedCenter))[0];
        if (center.y > 60.0F && radius >= 28.0F && radius <= 58.0F &&
            centerBrightness > 40.0) {
            coins.push_back({center, radius});
        }
    }

    // Read the image from top-left to bottom-right, matching the photographed
    // arrangement of the coins.
    std::sort(coins.begin(), coins.end(), [](const Coin& lhs, const Coin& rhs) {
        const int lhsRow = cvRound(lhs.center.y / 65.0);
        const int rhsRow = cvRound(rhs.center.y / 65.0);
        if (lhsRow != rhsRow) {
            return lhsRow < rhsRow;
        }
        return lhs.center.x < rhs.center.x;
    });

    cv::Mat result = image.clone();
    const cv::Scalar contourColor(255, 0, 255);
    const cv::Scalar centerColor(0, 255, 0);

    for (std::size_t index = 0; index < coins.size(); ++index) {
        const Coin& coin = coins[index];
        cv::circle(result, coin.center, cvRound(coin.radius), contourColor, 3,
                   cv::LINE_AA);
        cv::circle(result, coin.center, 4, centerColor, cv::FILLED, cv::LINE_AA);
        cv::circle(result, coin.center, 7, centerColor, 1, cv::LINE_AA);

        const int padding = 5;
        const int radius = cvRound(coin.radius) + padding;
        cv::Rect cropRect(
            cvRound(coin.center.x) - radius,
            cvRound(coin.center.y) - radius,
            2 * radius + 1,
            2 * radius + 1);
        cropRect &= cv::Rect(0, 0, image.cols, image.rows);
        if (cropRect.empty()) {
            continue;
        }

        cv::Mat crop = image(cropRect).clone();
        cv::Mat coinMask = cv::Mat::zeros(crop.size(), CV_8U);
        cv::circle(coinMask,
                   cv::Point(cvRound(coin.center.x) - cropRect.x,
                             cvRound(coin.center.y) - cropRect.y),
                   cvRound(coin.radius) + 3, 255, cv::FILLED, cv::LINE_AA);
        cv::bitwise_and(crop, crop, crop, coinMask);

        char filename[64];
        std::snprintf(filename, sizeof(filename), "part1_coin_%02zu.png",
                      index + 1);
        cv::imwrite((outputDir / filename).string(), crop);
    }

    const bool saved =
        cv::imwrite((outputDir / "part1_coins_result.png").string(), result);
    if (!saved) {
        std::cerr << "Failed to save the result image.\n";
        return 1;
    }

    std::cout << "Detected " << coins.size()
              << " coins. Results written to " << outputDir << '\n';
    return coins.empty() ? 2 : 0;
}
