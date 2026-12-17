#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace {

struct LightBar {
    cv::Point2d center{};
    cv::Point2d axis{0.0, -1.0};
    double length{};
    double thickness{};
    double area{};
    double fill{};
    double brightness{};
};

struct PairCandidate {
    double score{};
    std::size_t first{};
    std::size_t second{};
};

std::vector<LightBar> extractBars(const cv::Mat& bgr, const cv::Mat& hsv,
                                  const cv::Mat& colorMask) {
    if (bgr.empty() || bgr.type() != CV_8UC3 || colorMask.empty()) {
        return {};
    }

    cv::Mat working = colorMask.clone();
    const cv::Mat closeKernel =
        cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
    const cv::Mat openKernel =
        cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
    cv::morphologyEx(working, working, cv::MORPH_CLOSE, closeKernel);
    cv::morphologyEx(working, working, cv::MORPH_OPEN, openKernel);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(working, contours, cv::RETR_EXTERNAL,
                     cv::CHAIN_APPROX_SIMPLE);

    std::vector<cv::Mat> hsvChannels;
    cv::split(hsv, hsvChannels);
    const cv::Mat& saturation = hsvChannels[1];
    const cv::Mat& value = hsvChannels[2];

    const int imageWidth = bgr.cols;
    const int imageHeight = bgr.rows;
    const double minimumLength =
        std::max(10.0, 0.008 * static_cast<double>(
                              std::min(imageWidth, imageHeight)));
    const bool isNormalImageSize = imageWidth >= 320 && imageHeight >= 240;

    std::vector<LightBar> bars;
    bars.reserve(contours.size());

    for (const auto& contour : contours) {
        const double contourArea = cv::contourArea(contour);
        if (contourArea < 12.0) {
            continue;
        }

        const cv::Rect bounds = cv::boundingRect(contour);
        if (bounds.width <= 0 || bounds.height <= 0 ||
            bounds.width > imageWidth || bounds.height > imageHeight) {
            continue;
        }

        cv::Mat component =
            cv::Mat::zeros(bounds.height, bounds.width, CV_8UC1);
        std::vector<cv::Point> shifted;
        shifted.reserve(contour.size());
        for (const cv::Point& point : contour) {
            shifted.emplace_back(point.x - bounds.x, point.y - bounds.y);
        }
        cv::drawContours(component, std::vector<std::vector<cv::Point>>{shifted},
                         0, cv::Scalar(255), cv::FILLED);

        std::vector<cv::Point> localPixels;
        cv::findNonZero(component, localPixels);
        if (localPixels.size() < 12) {
            continue;
        }

        double sumX = 0.0;
        double sumY = 0.0;
        double brightnessSum = 0.0;
        double saturationSum = 0.0;
        for (const cv::Point& point : localPixels) {
            const int x = bounds.x + point.x;
            const int y = bounds.y + point.y;
            sumX += static_cast<double>(x);
            sumY += static_cast<double>(y);
            brightnessSum += static_cast<double>(value.at<std::uint8_t>(y, x));
            saturationSum +=
                static_cast<double>(saturation.at<std::uint8_t>(y, x));
        }

        const double pointCount = static_cast<double>(localPixels.size());
        const cv::Point2d mean(sumX / pointCount, sumY / pointCount);

        double covarianceXX = 0.0;
        double covarianceXY = 0.0;
        double covarianceYY = 0.0;
        for (const cv::Point& point : localPixels) {
            const double dx =
                static_cast<double>(bounds.x + point.x) - mean.x;
            const double dy =
                static_cast<double>(bounds.y + point.y) - mean.y;
            covarianceXX += dx * dx;
            covarianceXY += dx * dy;
            covarianceYY += dy * dy;
        }
        covarianceXX /= pointCount;
        covarianceXY /= pointCount;
        covarianceYY /= pointCount;

        const double theta =
            0.5 * std::atan2(2.0 * covarianceXY,
                             covarianceXX - covarianceYY);
        cv::Point2d axis(std::cos(theta), std::sin(theta));
        if (axis.y > 0.0) {
            axis = -axis;
        }
        const cv::Point2d perpendicular(-axis.y, axis.x);

        double minimumAlong = std::numeric_limits<double>::infinity();
        double maximumAlong = -std::numeric_limits<double>::infinity();
        double minimumAcross = std::numeric_limits<double>::infinity();
        double maximumAcross = -std::numeric_limits<double>::infinity();
        for (const cv::Point& point : localPixels) {
            const cv::Point2d offset(
                static_cast<double>(bounds.x + point.x) - mean.x,
                static_cast<double>(bounds.y + point.y) - mean.y);
            const double along = offset.dot(axis);
            const double across = offset.dot(perpendicular);
            minimumAlong = std::min(minimumAlong, along);
            maximumAlong = std::max(maximumAlong, along);
            minimumAcross = std::min(minimumAcross, across);
            maximumAcross = std::max(maximumAcross, across);
        }

        const double length = maximumAlong - minimumAlong + 1.0;
        const double thickness = maximumAcross - minimumAcross + 1.0;
        if (length < minimumLength || length > 0.65 * imageHeight ||
            thickness < 1.8 || thickness > 0.25 * imageWidth) {
            continue;
        }

        const double aspect =
            length / std::max(thickness, std::numeric_limits<double>::epsilon());
        if (aspect < 1.25 || aspect > 15.0) {
            continue;
        }

        const double fill = contourArea / std::max(1.0, length * thickness);
        if (fill < 0.32) {
            continue;
        }

        if (isNormalImageSize && std::abs(axis.y) < 0.35) {
            continue;
        }

        const double brightness = brightnessSum / pointCount;
        const double saturationAverage = saturationSum / pointCount;
        if (brightness < 125.0 || saturationAverage < 85.0) {
            continue;
        }

        const cv::Point2d center =
            mean + axis * ((maximumAlong + minimumAlong) * 0.5) +
            perpendicular * ((maximumAcross + minimumAcross) * 0.5);
        bars.push_back(
            {center, axis, length, thickness, contourArea, fill, brightness});
    }

    return bars;
}

double pairScore(const LightBar& inputA, const LightBar& inputB) {
    const LightBar* left = &inputA;
    const LightBar* right = &inputB;
    if (left->center.x > right->center.x) {
        std::swap(left, right);
    }

    const double dx = right->center.x - left->center.x;
    const double dy = right->center.y - left->center.y;
    const double averageLength = (left->length + right->length) * 0.5;
    if (averageLength <= 0.0) {
        return -1.0;
    }

    const double separationRatio = dx / averageLength;
    if (separationRatio < 0.80 || separationRatio > 6.50 ||
        std::abs(dy) > 1.10 * averageLength) {
        return -1.0;
    }

    const double lengthRatio =
        std::max(left->length, right->length) /
        std::max(1.0, std::min(left->length, right->length));
    const double thicknessRatio =
        std::max(left->thickness, right->thickness) /
        std::max(0.1, std::min(left->thickness, right->thickness));
    if (lengthRatio > 3.0 || thicknessRatio > 7.0) {
        return -1.0;
    }

    const double alignment =
        std::abs(left->axis.dot(right->axis));
    if (alignment < 0.65) {
        return -1.0;
    }

    const cv::Point2d leftTop =
        left->center + left->axis * (left->length * 0.5);
    const cv::Point2d rightTop =
        right->center + right->axis * (right->length * 0.5);
    const cv::Point2d leftBottom =
        left->center - left->axis * (left->length * 0.5);
    const cv::Point2d rightBottom =
        right->center - right->axis * (right->length * 0.5);
    const double topDelta = std::abs(leftTop.y - rightTop.y);
    const double bottomDelta = std::abs(leftBottom.y - rightBottom.y);
    if (topDelta > 1.50 * averageLength ||
        bottomDelta > 1.50 * averageLength) {
        return -1.0;
    }

    const double areaScore =
        std::sqrt(std::max(1.0, left->area * right->area));
    const double geometry =
        alignment *
        std::exp(-std::abs(lengthRatio - 1.0) * 1.10) *
        std::exp(-std::abs(thicknessRatio - 1.0) * 0.35) *
        std::exp(-std::abs(dy) / std::max(1.0, averageLength)) *
        std::exp(-std::abs(topDelta - bottomDelta) /
                 std::max(1.0, averageLength));
    return areaScore * geometry;
}

std::vector<cv::Point2i> armorCorners(const LightBar& firstBar,
                                      const LightBar& secondBar) {
    const LightBar* left = &firstBar;
    const LightBar* right = &secondBar;
    if (left->center.x > right->center.x) {
        std::swap(left, right);
    }

    auto outwardSide = [](const LightBar& bar, double direction) {
        cv::Point2d side(bar.axis.y, -bar.axis.x);
        if (side.x * direction < 0.0) {
            side = -side;
        }
        return side;
    };

    const cv::Point2d leftSide = outwardSide(*left, -1.0);
    const cv::Point2d rightSide = outwardSide(*right, 1.0);
    const cv::Point2d topOffsetLeft =
        left->axis * (left->length * 0.5) +
        leftSide * (left->thickness * 0.5);
    const cv::Point2d bottomOffsetLeft =
        -left->axis * (left->length * 0.5) +
        leftSide * (left->thickness * 0.5);
    const cv::Point2d topOffsetRight =
        right->axis * (right->length * 0.5) +
        rightSide * (right->thickness * 0.5);
    const cv::Point2d bottomOffsetRight =
        -right->axis * (right->length * 0.5) +
        rightSide * (right->thickness * 0.5);

    const std::array<cv::Point2d, 4> points{
        left->center + topOffsetLeft,
        left->center + bottomOffsetLeft,
        right->center + bottomOffsetRight,
        right->center + topOffsetRight,
    };

    std::vector<cv::Point2i> result;
    result.reserve(4);
    for (const cv::Point2d& point : points) {
        result.emplace_back(cvRound(point.x), cvRound(point.y));
    }
    return result;
}

}

std::vector<std::vector<cv::Point2i>> Detect(const cv::Mat& bgr) {
    if (bgr.empty() || bgr.type() != CV_8UC3) {
        return {};
    }

    const int width = bgr.cols;
    const int height = bgr.rows;
    if (width < 32 || height < 32) {
        return {};
    }

    cv::Mat hsv;
    cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);

    cv::Mat redLow;
    cv::Mat redHigh;
    cv::Mat redMask;
    cv::inRange(hsv, cv::Scalar(0, 80, 140), cv::Scalar(35, 255, 255),
                redLow);
    cv::inRange(hsv, cv::Scalar(165, 80, 140), cv::Scalar(179, 255, 255),
                redHigh);
    cv::bitwise_or(redLow, redHigh, redMask);

    cv::Mat blueMask;
    cv::inRange(hsv, cv::Scalar(75, 80, 140), cv::Scalar(140, 255, 255),
                blueMask);

    std::vector<std::vector<cv::Point2i>> armors;
    armors.reserve(8);

    const std::array<cv::Mat, 2> masks{redMask, blueMask};
    for (const cv::Mat& colorMask : masks) {
        if (armors.size() >= 8) {
            break;
        }
        const std::vector<LightBar> bars =
            extractBars(bgr, hsv, colorMask);
        if (bars.size() < 2) {
            continue;
        }

        std::vector<PairCandidate> pairs;
        for (std::size_t i = 0; i < bars.size(); ++i) {
            for (std::size_t j = i + 1; j < bars.size(); ++j) {
                const double score = pairScore(bars[i], bars[j]);
                if (score >= 80.0) {
                    pairs.push_back({score, i, j});
                }
            }
        }

        std::sort(pairs.begin(), pairs.end(),
                  [](const PairCandidate& lhs, const PairCandidate& rhs) {
                      return lhs.score > rhs.score;
                  });

        std::set<std::size_t> usedBars;
        for (const PairCandidate& pair : pairs) {
            if (usedBars.count(pair.first) != 0 ||
                usedBars.count(pair.second) != 0) {
                continue;
            }
            armors.push_back(
                armorCorners(bars[pair.first], bars[pair.second]));
            usedBars.insert(pair.first);
            usedBars.insert(pair.second);
            if (armors.size() >= 8) {
                break;
            }
        }
    }

    return armors;
}

#ifdef ARMOR_BUILD_DEMO
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>

namespace {

void drawArmors(cv::Mat& image,
                const std::vector<std::vector<cv::Point2i>>& armors) {
    for (const auto& armor : armors) {
        if (armor.size() != 4) {
            continue;
        }
        std::vector<std::vector<cv::Point>> polygon{
            {armor[0], armor[1], armor[2], armor[3]}};
        cv::polylines(image, polygon, true, cv::Scalar(0, 255, 0), 2,
                      cv::LINE_AA);
        const cv::Point center =
            (armor[0] + armor[1] + armor[2] + armor[3]) * 0.25;
        cv::circle(image, center, 4, cv::Scalar(0, 255, 255), cv::FILLED,
                   cv::LINE_AA);
        for (const cv::Point& corner : armor) {
            cv::circle(image, corner, 4, cv::Scalar(255, 255, 0),
                       cv::FILLED, cv::LINE_AA);
        }
    }
}

int processVideo(const std::string& inputPath, const std::string& outputPath) {
    cv::VideoCapture capture(inputPath);
    if (!capture.isOpened()) {
        std::cerr << "Cannot open video: " << inputPath << '\n';
        return 1;
    }

    cv::VideoWriter writer;
    if (!outputPath.empty()) {
        const double fps = capture.get(cv::CAP_PROP_FPS);
        const int width = static_cast<int>(
            capture.get(cv::CAP_PROP_FRAME_WIDTH));
        const int height = static_cast<int>(
            capture.get(cv::CAP_PROP_FRAME_HEIGHT));
        writer.open(outputPath, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'),
                    fps > 0.0 ? fps : 30.0, cv::Size(width, height));
    }

    std::size_t frameCount = 0;
    std::size_t detectedFrames = 0;
    std::size_t totalDetections = 0;
    double totalMilliseconds = 0.0;
    cv::Mat frame;
    while (capture.read(frame)) {
        const auto begin = std::chrono::steady_clock::now();
        const auto armors = Detect(frame);
        const auto end = std::chrono::steady_clock::now();
        totalMilliseconds +=
            std::chrono::duration<double, std::milli>(end - begin).count();
        ++frameCount;
        if (!armors.empty()) {
            ++detectedFrames;
            totalDetections += armors.size();
        }

        if (writer.isOpened()) {
            drawArmors(frame, armors);
            writer.write(frame);
        }
    }

    std::cout << "frames=" << frameCount
              << ", detected_frames=" << detectedFrames
              << ", total_detections=" << totalDetections
              << ", average_ms="
              << (frameCount == 0 ? 0.0 : totalMilliseconds / frameCount)
              << '\n';
    return frameCount == 0 ? 2 : 0;
}

}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cout << "Usage: armor_detector <image-or-video> [output]\n";
        return 1;
    }

    const std::string inputPath = argv[1];
    const std::string outputPath = argc > 2 ? argv[2] : "";
    const std::string extension =
        std::filesystem::path(inputPath).extension().string();
    const bool isVideo =
        extension == ".avi" || extension == ".mp4" || extension == ".mov" ||
        extension == ".mkv";
    if (isVideo) {
        return processVideo(inputPath, outputPath);
    }

    cv::Mat image = cv::imread(inputPath, cv::IMREAD_COLOR);
    if (image.empty()) {
        std::cerr << "Cannot open image: " << inputPath << '\n';
        return 1;
    }

    const auto armors = Detect(image);
    std::cout << "detections=" << armors.size() << '\n';
    for (const auto& armor : armors) {
        for (const cv::Point& point : armor) {
            std::cout << '(' << point.x << ',' << point.y << ") ";
        }
        std::cout << '\n';
    }

    drawArmors(image, armors);
    if (!outputPath.empty()) {
        cv::imwrite(outputPath, image);
    } else {
        cv::imshow("Task 3 - Armor Detector", image);
        cv::waitKey(0);
        cv::destroyAllWindows();
    }
    return 0;
}
#endif
