#include <opencv2/opencv.hpp>
#include <iostream>
#include <filesystem>

namespace fs = std::filesystem;
using namespace cv;
using namespace std;

/* ===== Filtracja wstępna ===== */
Mat preprocess(const Mat& img, bool useGaussian = true) { // Do sprawdzenia czy powinien być w tym miejscu ten Gauss czy w innym miejscu
    Mat out;
    if (useGaussian)
        GaussianBlur(img, out, Size(5,5), 1.0);
    else
        img.copyTo(out);
    return out;
}

/* ===== Sobel ===== */
Mat sobelEdge(const Mat& gray) {
    Mat gx, gy, mag;
    Sobel(gray, gx, CV_32F, 1, 0, 3);
    Sobel(gray, gy, CV_32F, 0, 1, 3);
    magnitude(gx, gy, mag);
    normalize(mag, mag, 0, 255, NORM_MINMAX);
    mag.convertTo(mag, CV_8U);
    return mag;
}

/* ===== Prewitt ===== */
Mat prewittEdge(const Mat& gray) {
    Mat gx, gy, mag;

    Mat kx = (Mat_<float>(3,3) <<
        -1, 0, 1,
        -1, 0, 1,
        -1, 0, 1);

    Mat ky = (Mat_<float>(3,3) <<
        -1, -1, -1,
         0,  0,  0,
         1,  1,  1);

    filter2D(gray, gx, CV_32F, kx);
    filter2D(gray, gy, CV_32F, ky);
    magnitude(gx, gy, mag);
    normalize(mag, mag, 0, 255, NORM_MINMAX);
    mag.convertTo(mag, CV_8U);
    return mag;
}

/* ===== Roberts ===== */
Mat robertsEdge(const Mat& gray) {
    Mat gx, gy, mag;

    Mat kx = (Mat_<float>(2,2) <<
        1, 0,
        0, -1);

    Mat ky = (Mat_<float>(2,2) <<
        0, 1,
        -1, 0);

    filter2D(gray, gx, CV_32F, kx);
    filter2D(gray, gy, CV_32F, ky);
    magnitude(gx, gy, mag);
    normalize(mag, mag, 0, 255, NORM_MINMAX);
    mag.convertTo(mag, CV_8U);
    return mag;
}

/* ===== Laplasjan ===== */
Mat laplacianEdge(const Mat& gray) {
    Mat lap;
    Laplacian(gray, lap, CV_32F, 3);
    convertScaleAbs(lap, lap);
    return lap;
}

/* ===== LoG ===== */
Mat logEdge(const Mat& gray) {
    Mat blur, lap;
    GaussianBlur(gray, blur, Size(5,5), 1.4);
    Laplacian(blur, lap, CV_32F, 3);
    convertScaleAbs(lap, lap);
    return lap;
}

/* ===== Canny ===== */
Mat cannyEdge(const Mat& gray) {
    Mat edges;
    Canny(gray, edges, 100, 200);
    return edges;
}

int main() {
    string folder = "original_images"; // folder z obrazami

    if (!fs::exists(folder) || !fs::is_directory(folder)) {
        cout << "Folder '" << folder << "' does not exist!\n";
        return -1;
    }

    // Nazwy metod i odpowiadające im foldery
    vector<pair<string, Mat(*)(const Mat&)>> methods = {
        {"sobelEdge", sobelEdge},
        {"prewittEdge", prewittEdge},
        {"robertsEdge", robertsEdge},
        {"laplacianEdge", laplacianEdge},
        {"logEdge", logEdge},
        {"cannyEdge", cannyEdge}
    };

    // Tworzenie folderów wyjściowych
    for (auto& method : methods) {
        if (!fs::exists(method.first)) {
            fs::create_directory(method.first);
        }
    }

    for (const auto& entry : fs::directory_iterator(folder)) {
        string path = entry.path().string();
        string filename = entry.path().stem().string(); // nazwa pliku bez rozszerzenia
        string ext = entry.path().extension().string(); // rozszerzenie

        Mat img = imread(path);
        if (img.empty()) {
            cout << "Cannot load image: " << path << endl;
            continue;
        }

        Mat gray;
        cvtColor(img, gray, COLOR_BGR2GRAY);
        Mat pre = preprocess(gray);

        // Przetwarzanie i zapisywanie wyników
        for (auto& method : methods) {
            Mat result = method.second(pre);
            string outPath = method.first + "/" + filename + "_" + method.first + ext;
            imwrite(outPath, result);
            cout << "Saved: " << outPath << endl;
        }
    }

    cout << "All images processed." << endl;
    return 0;
}