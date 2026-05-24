#include "header.hpp"

void save_to_csv(const vec2d& U, const vec2d& VL, const vec2d& VR, double dx, const std::string& filename) {
    std::ofstream file(filename);

    // ヘッダー行
    file << "# Cell Values\n";
    file << "x_cell,U\n";

    // セル平均値の出力
    for (int m = 0; m < num_var; ++m) {
        for (int i = 0; i < nx; ++i) {
            double x_cell = (i + 0.5) * dx;
            file << x_cell << "," << U[m][i + ng] << "\n";
        }
    }
    
    // 境界値データの区切り
    file << "\n# Boundary Values\n";
    file << "x_boundary,VL,VR\n";

    // 境界値の出力
    for (int m = 0; m < num_var; ++m) {
        for (int i = 0; i <= nx; ++i) {
            double x_boundary = i * dx;
            file << x_boundary << "," << VL[m][i + ng] << "," << VR[m][i + ng] << "\n";
        }
    }
}

void save_to_csv2(const vec2d& U, const vec2d& VL, const vec2d& VR, const vec2d& VL2, const vec2d& VR2, double dx, const std::string& filename) {
    std::ofstream file(filename);

    // ヘッダー行
    file << "# Cell Values\n";
    file << "x_cell,U\n";

    // セル平均値の出力
    for (int m = 0; m < num_var; ++m) {
        for (int i = 0; i < nx; ++i) {
            double x_cell = (i + 0.5) * dx;
            file << x_cell << "," << U[m][i + ng] << "\n";
        }
    }

    // 境界値データの区切り
    file << "\n# Boundary Values\n";
    file << "x_boundary,VL,VR,VL2,VR2\n";

    // 境界値の出力
    for (int m = 0; m < num_var; ++m) {
        for (int i = 0; i <= nx; ++i) {
            double x_boundary = i * dx;
            file << x_boundary << "," << VL[m][i + ng] << "," << VR[m][i + ng] << "," << VL2[m][i + ng] << "," << VR2[m][i + ng] << "\n";
        }
    }
}