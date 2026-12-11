#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#ifndef TASK2_ROOT
#define TASK2_ROOT "."
#endif

namespace fs = std::filesystem;

namespace {

struct Candidate {
    std::vector<cv::Point> contour;
    cv::RotatedRect rectangle;
    double score{};
};

std::array<cv::Point2f, 4> orderedCorners(const cv::RotatedRect& rectangle) {
    std::array<cv::Point2f, 4> points;
    rectangle.points(points.data());
    std::sort(points.begin(), points.end(),
              [](const cv::Point2f& lhs, const cv::Point2f& rhs) {
                  return lhs.x < rhs.x;
              });

    std::array<cv::Point2f, 4> ordered;
    if (points[0].y < points[1].y) {
        ordered[0] = points[0];  // top-left
        ordered[3] = points[1];  // bottom-left
    } else {
        ordered[0] = points[1];
        ordered[3] = points[0];
    }
    if (points[2].y < points[3].y) {
        ordered[1] = points[2];  // top-right
        ordered[2] = points[3];  // bottom-right
    } else {
        ordered[1] = points[3];
        ordered[2] = points[2];
    }
    return ordered;
}

double distance(const cv::Point2f& lhs, const cv::Point2f& rhs) {
    return cv::norm(lhs - rhs);
}

cv::Mat rectify(const cv::Mat& image, const cv::RotatedRect& rectangle) {
    const auto corners = orderedCorners(rectangle);
    int width = cvRound(std::max(distance(corners[0], corners[1]),
                                 distance(corners[3], corners[2])));
    int height = cvRound(std::max(distance(corners[0], corners[3]),
                                  distance(corners[1], corners[2])));
    width = std::max(width, 2);
    height = std::max(height, 2);

    const std::array<cv::Point2f, 4> destination{
        cv::Point2f(0.0F, 0.0F),
        cv::Point2f(static_cast<float>(width - 1), 0.0F),
        cv::Point2f(static_cast<float>(width - 1),
                    static_cast<float>(height - 1)),
        cv::Point2f(0.0F, static_cast<float>(height - 1))};
    const cv::Mat transform = cv::getPerspectiveTransform(corners.data(),
                                                          destination.data());

    cv::Mat output;
    cv::warpPerspective(image, output, transform, cv::Size(width, height),
                        cv::INTER_CUBIC, cv::BORDER_REPLICATE);
    return output;
}

std::vector<Candidate> findCandidates(const cv::Mat& image,
                                      const cv::Scalar& lower,
                                      const cv::Scalar& upper) {
    cv::Mat hsv;
    cv::cvtColor(image, hsv, cv::COLOR_BGR2HSV);
    cv::GaussianBlur(hsv, hsv, cv::Size(5, 5), 0.0);

    cv::Mat mask;
    cv::inRange(hsv, lower, upper, mask);
    const cv::Mat closeKernel =
        cv::getStructuringElement(cv::MORPH_RECT, cv::Size(11, 11));
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, closeKernel);
    const cv::Mat openKernel =
        cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, openKernel);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL,
                     cv::CHAIN_APPROX_SIMPLE);

    const double imageArea = static_cast<double>(image.total());
    const double minimumArea = imageArea * 0.004;
    const double maximumArea = imageArea * 0.16;

    std::vector<Candidate> candidates;
    for (const auto& contour : contours) {
        const cv::RotatedRect rectangle = cv::minAreaRect(contour);
        const double rectangleArea =
            static_cast<double>(rectangle.size.width) * rectangle.size.height;
        const double contourArea = cv::contourArea(contour);
        const double shortSide =
            std::min(rectangle.size.width, rectangle.size.height);
        const double longSide =
            std::max(rectangle.size.width, rectangle.size.height);
        const double aspect = longSide / std::max(1.0, shortSide);
        const double fill = contourArea / std::max(1.0, rectangleArea);

        if (rectangleArea < minimumArea || rectangleArea > maximumArea ||
            shortSide < 45.0 || aspect < 1.55 || aspect > 5.5 || fill < 0.42) {
            continue;
        }

        const double score = rectangleArea * (0.65 + fill) * std::min(aspect, 3.0);
        candidates.push_back({contour, rectangle, score});
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate& lhs, const Candidate& rhs) {
                  return lhs.score > rhs.score;
              });
    return candidates;
}

}  // namespace

int main(int argc, char** argv) {
    const fs::path taskRoot =
        argc > 1 ? fs::path(argv[1]) : fs::path(TASK2_ROOT);
    const fs::path imagesDir = taskRoot / "images";
    const fs::path blueDir = taskRoot / "blue";
    const fs::path greenDir = taskRoot / "green";
    fs::create_directories(blueDir);
    fs::create_directories(greenDir);

    for (int imageIndex = 1; imageIndex <= 3; ++imageIndex) {
        const fs::path inputPath = imagesDir / ("test" + std::to_string(imageIndex) + ".png");
        cv::Mat image = cv::imread(inputPath.string(), cv::IMREAD_COLOR);
        if (image.empty()) {
            std::cerr << "Cannot read image: " << inputPath << '\n';
            return 1;
        }

        // Blue paint and the emerald-green sign are considerably more
        // saturated than the pale sky and most of the tree canopy.
        const auto blueCandidates =
            findCandidates(image, cv::Scalar(98, 75, 45), cv::Scalar(132, 255, 255));
        const auto greenCandidates =
            findCandidates(image, cv::Scalar(68, 120, 45), cv::Scalar(102, 255, 255));

        if (blueCandidates.empty() || greenCandidates.empty()) {
            std::cerr << "Sign detection failed for image " << imageIndex
                      << " (blue=" << blueCandidates.size()
                      << ", green=" << greenCandidates.size() << ")\n";
            return 2;
        }

        const Candidate& blue = blueCandidates.front();
        const Candidate& green = greenCandidates.front();
        const cv::Mat blueCrop = rectify(image, blue.rectangle);
        const cv::Mat greenCrop = rectify(image, green.rectangle);

        const std::string suffix = std::to_string(imageIndex);
        cv::imwrite((blueDir / ("part1_blue_" + suffix + ".png")).string(),
                    blueCrop);
        cv::imwrite((greenDir / ("part1_green_" + suffix + ".png")).string(),
                    greenCrop);

        cv::Mat overview = image.clone();
        std::array<cv::Point2f, 4> bluePoints;
        blue.rectangle.points(bluePoints.data());
        std::array<cv::Point2f, 4> greenPoints;
        green.rectangle.points(greenPoints.data());
        std::vector<std::vector<cv::Point>> bluePolygon(1);
        std::vector<std::vector<cv::Point>> greenPolygon(1);
        for (const auto& point : bluePoints) {
            bluePolygon[0].emplace_back(cvRound(point.x), cvRound(point.y));
        }
        for (const auto& point : greenPoints) {
            greenPolygon[0].emplace_back(cvRound(point.x), cvRound(point.y));
        }
        cv::polylines(overview, bluePolygon, true, cv::Scalar(255, 120, 0), 4,
                      cv::LINE_AA);
        cv::polylines(overview, greenPolygon, true, cv::Scalar(0, 200, 0), 4,
                      cv::LINE_AA);
        cv::putText(overview, "BLUE", bluePolygon[0][0], cv::FONT_HERSHEY_SIMPLEX,
                    0.8, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
        cv::putText(overview, "GREEN", greenPolygon[0][0], cv::FONT_HERSHEY_SIMPLEX,
                    0.8, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
        cv::imwrite((taskRoot / ("part1_detection_" + suffix + ".png")).string(),
                    overview);

        std::cout << "Image " << imageIndex << ": saved blue and green signs.\n";
    }

    return 0;
}
