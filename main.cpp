#include "header.hpp"  // 追加

#if scheme == 3 || scheme == 4 || scheme == 5 || scheme == 12 || scheme == 13 || scheme == 14
const int ng = 3; // ゴーストセルの数
#else
const int ng = 2; // ゴーストセルの数
#endif
const int nx = 2000000; // セル数（学習データ生成）
// const int nx = 10; // セル数（デバッグ用）
const int loop = 1; // ループ回数（計算コスト比較時に1000などに設定）
const int NX = nx + 2 * ng; // 配列の全体のサイズ

Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "test");
std::unique_ptr<Ort::Session> session;
std::string input_name;
std::string output_name;

int main() {
    
    // 乱数生成器の設定
    std::random_device rd;
    // std::mt19937 gen(rd()); // 乱数は実行するたびに変わる
    int seed = 12345;
    std::mt19937 gen(seed); // 乱数の再現性を持たせるために固定
    std::uniform_real_distribution<> dis(0.0, 1.0);  // 0.0から1.0の範囲で乱数を生成

    int NX = nx + 2 * ng;
    vec2d U(num_var, vec1d(NX, 0.0));
    vec2d VL(num_var, vec1d(NX + 1, 0.0));
    vec2d VR(num_var, vec1d(NX + 1, 0.0));
    #if scheme == 3 || scheme == 5 || scheme == 6 || scheme == 12 || scheme == 14
    vec2d VL2(num_var, vec1d(NX + 1, 0.0));
    vec2d VR2(num_var, vec1d(NX + 1, 0.0));
    #if MTBVD_type == 1
    vec3d TBV(2, vec2d(num_var, vec1d(NX, 0.0)));
    #elif MTBVD_type == 2
    vec2i BVDselection(num_var, vec1i(NX, 0));
    #endif
    #endif
    #if scheme == 4 || scheme == 5 || scheme == 13 || scheme == 14
    vec1f input_data(num_var * input_num * (nx + 2));
    vec1f output_data(num_var * (nx + 2));
    vec2f output_data_2D(num_var, vec1f(nx + 2));
    #endif

    // 乱数生成を一度に行う
    for (auto& vec : U) {
        std::generate(vec.begin(), vec.end(), [&]() { return dis(gen); });
    }

    #if scheme == 4 || scheme == 5 || scheme == 13 || scheme == 14
    initializeModel();
    #endif

    // 再構築の実行時間を計測
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < loop; ++i) {
        #if scheme == 1
        reconstruction_MUSCL(U, VL, VR);
        #elif scheme == 2
        reconstruction_THINC(U, VL, VR);
        #elif scheme == 3
        #if MTBVD_type == 1
        reconstruction_MTBVD(U, VL, VR, VL2, VR2, TBV);
        #elif MTBVD_type == 2
        reconstruction_MTBVD2(U, VL, VR, VL2, VR2, BVDselection);
        #endif
        #elif scheme == 4
        reconstruction_deepMTBVD(U, VL, VR, input_data, output_data);
        #elif scheme == 5
        reconstruction_MTBVD2(U, VL, VR, VL2, VR2, BVDselection);
        reconstruction_deepMTBVD(U, VL, VR, input_data, output_data);
        #elif scheme == 6
        reconstruction_MUSCL(U, VL, VR);
        reconstruction_THINC(U, VL2, VR2);
        #elif scheme == 11
        reconstruction_WENO3(U, VL, VR);
        #elif scheme == 12
        reconstruction_WTBVD(U, VL, VR, VL2, VR2, BVDselection);
        #elif scheme == 13
        reconstruction_deepWTBVD(U, VL, VR, input_data, output_data);
        #elif scheme == 14
        reconstruction_WTBVD(U, VL, VR, VL2, VR2, BVDselection);
        reconstruction_deepWTBVD(U, VL, VR, input_data, output_data);
        #endif
    }
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;
    std::cout << "Reconstruction took " << elapsed.count() << " seconds.\n";

    // プロットの生成
    // plot_results(U, VL, VR, dx);

    // CSVファイルへの保存
    double dx = 1.0 / nx;  // セルの幅
    if (nx<=10){
        #if scheme == 3 || scheme == 5 || scheme == 6 || scheme == 12 || scheme == 14
        save_to_csv2(U, VL, VR, VL2, VR2, dx, "output.csv");
        #else
        save_to_csv(U, VL, VR, dx, "output.csv");
        #endif
    }

    #if scheme == 4 || scheme == 5 || scheme == 13 || scheme == 14
    // 1次元配列のoutput_dataを2次元配列に変換
    for (int m = 0; m < num_var; ++m) {
        for (int i = 0; i < nx + 2; ++i) {
            output_data_2D[m][i] = output_data[m * (nx + 2) + i];
        }
    }
    // output_dataの始めと終わりに(ng-1)個の要素を追加
    for (int m = 0; m < num_var; ++m) {
        output_data_2D[m].insert(output_data_2D[m].begin(), ng - 1, 0.0f);
        output_data_2D[m].insert(output_data_2D[m].end(), ng - 1, 0.0f);
        if (output_data_2D[m].size() != static_cast<size_t>(NX)) {
            std::cerr << "Error: output_data[m] size is not equal to NX." << std::endl;
            return -1;
        }
    }
    // output_dataの要素が0.5以上の割合を表示
    int count = 0;
    for (int m = 0; m < num_var; ++m) {
        count += std::count_if(output_data_2D[m].begin() + ng, output_data_2D[m].begin() + ng + nx, [](float val) { return val >= 0.5; });
    }
    double ratio = static_cast<double>(count) / (num_var * nx);
    std::cout << "Ratio of output_data elements >= 0.5: " << ratio << std::endl;
    #endif

    #if (scheme == 3 && MTBVD_type == 2) || scheme == 5 || scheme == 12 || scheme == 14
    // BVDselectionの要素が1の割合を表示
    int bvd_count = 0;
    for (int m = 0; m < num_var; ++m) {
        bvd_count += std::count(BVDselection[m].begin() + ng, BVDselection[m].begin() + ng + nx, 1);
    }
    double bvd_ratio = static_cast<double>(bvd_count) / (nx * num_var);
    std::cout << "Ratio of BVDselection elements == 1: " << bvd_ratio << std::endl;
    #endif

    #if scheme==3 || scheme==12
    // 学習用データの出力
    if (1){
        int three_cell_monotonic_count = 0;
        #if scheme == 3
        std::string scheme_name = "M-T-BVD";
        #elif scheme == 12
        #if WENO_type == 1
        std::string scheme_name = "WJS3-T-BVD";
        #elif WENO_type == 3
        std::string scheme_name = "WZ3-T-BVD";
        #elif WENO_type == 10
        std::string scheme_name = "WP3-T-BVD";
        #endif
        #endif
        std::string filename = "./Data_raw/RawData_seed" + std::to_string(seed) + "_" + scheme_name + ".csv";
        std::ofstream csv_file(filename);
        // csv_file << "U[i-2] U[i-1] U[i] U[i+1] U[i+2] monotonicity\n";
        int m=0;
        for (size_t i = ng; i < ng + nx; ++i) {
            // 隣り合う3つのセルがすべて単調解となるセルに限定
            if (i > ng && i < ng + nx - 1) {
                if ((U[m][i - 1] - U[m][i - 2]) * (U[m][i] - U[m][i - 1]) > 0 &&
                    (U[m][i] - U[m][i - 1]) * (U[m][i + 1] - U[m][i]) > 0 &&
                    (U[m][i + 1] - U[m][i]) * (U[m][i + 2] - U[m][i + 1]) > 0) {
                    ++three_cell_monotonic_count;
                    // 隣り合う5セルの値とBVDselectionの値をCSVファイルに出力
                    for (int j = -2; j <= 2; ++j) {
                        csv_file << U[m][i + j] << "\t";
                    }
                    csv_file << 1 << "\t" << BVDselection[m][i] << "\n";
                }
            }
        }
        csv_file.close();
        std::cout << "Three-cell monotonic count: " << three_cell_monotonic_count << std::endl;
    }
    #endif
    
    #if scheme == 5 || scheme == 14
    // output_dataを0.5以上の場合は1、0.5未満の場合は0とみなし、BVDselectionと一致している割合を表示
    int match_count = 0;
    int monotonic_count = 0;
    int monotonic_match_count = 0;
    int three_cell_monotonic_count = 0;
    int three_cell_monotonic_match_count = 0;
    int monotonic_output_count = 0;
    int monotonic_bvd_count = 0;
    int three_cell_monotonic_output_count = 0;
    int three_cell_monotonic_bvd_count = 0;

    // std::ofstream csv_file("./Data_raw/output_raw_data.csv");
    // csv_file << "U[i-2] U[i-1] U[i] U[i+1] U[i+2] monotonicity BVDselection\n";
    int m=0;
    for (size_t i = ng; i < ng + nx; ++i) {
        int output_val = (output_data_2D[m][i] >= 0.5) ? 1 : 0;
        if (output_val == BVDselection[m][i]) {
            ++match_count;
        }
        // 単調な解に限定
        if ((U[m][i] - U[m][i - 1]) * (U[m][i + 1] - U[m][i]) > 0) {
            ++monotonic_count;
            if (output_val == BVDselection[m][i]) {
                ++monotonic_match_count;
            }
            if (output_val == 1) {
                ++monotonic_output_count;
            }
            if (BVDselection[m][i] == 1) {
                ++monotonic_bvd_count;
            }
        }
        // 隣り合う3つのセルがすべて単調解となるセルに限定
        if (i > ng && i < ng + nx - 1) {
            if ((U[m][i - 1] - U[m][i - 2]) * (U[m][i] - U[m][i - 1]) > 0 &&
                (U[m][i] - U[m][i - 1]) * (U[m][i + 1] - U[m][i]) > 0 &&
                (U[m][i + 1] - U[m][i]) * (U[m][i + 2] - U[m][i + 1]) > 0) {
                ++three_cell_monotonic_count;
                if (output_val == BVDselection[m][i]) {
                    ++three_cell_monotonic_match_count;
                }
                if (output_val == 1) {
                    ++three_cell_monotonic_output_count;
                }
                if (BVDselection[m][i] == 1) {
                    ++three_cell_monotonic_bvd_count;
                }
                // 隣り合う5セルの値とBVDselectionの値をCSVファイルに出力
                // for (int j = -2; j <= 2; ++j) {
                //     csv_file << U[m][i + j] << "\t";
                // }
                // csv_file << 1 << "\t" << BVDselection[m][i] << "\n";
            }
        }
    }

    // csv_file.close();

    double match_ratio = static_cast<double>(match_count) / nx;
    double monotonic_ratio = static_cast<double>(monotonic_count) / nx;
    double monotonic_match_ratio = static_cast<double>(monotonic_match_count) / monotonic_count;
    double three_cell_monotonic_ratio = static_cast<double>(three_cell_monotonic_count) / nx;
    double three_cell_monotonic_match_ratio = static_cast<double>(three_cell_monotonic_match_count) / three_cell_monotonic_count;
    double monotonic_output_ratio = static_cast<double>(monotonic_output_count) / monotonic_count;
    double monotonic_bvd_ratio = static_cast<double>(monotonic_bvd_count) / monotonic_count;
    double three_cell_monotonic_output_ratio = static_cast<double>(three_cell_monotonic_output_count) / three_cell_monotonic_count;
    double three_cell_monotonic_bvd_ratio = static_cast<double>(three_cell_monotonic_bvd_count) / three_cell_monotonic_count;

    std::cout << "Ratio of matching elements between output_data_2D[m] and BVDselection: " << match_ratio << std::endl;
    std::cout << "----------------------------------------------------------------------" << std::endl;
    std::cout << "Ratio of monotonic elements in U: " << monotonic_ratio << std::endl;
    std::cout << "Ratio of output_data elements >= 0.5 in monotonic regions: " << monotonic_output_ratio << std::endl;
    std::cout << "Ratio of BVDselection elements == 1 in monotonic regions: " << monotonic_bvd_ratio << std::endl;
    std::cout << "Ratio of matching elements in monotonic regions: " << monotonic_match_ratio << std::endl;
    std::cout << "----------------------------------------------------------------------" << std::endl;
    std::cout << "Ratio of three-cell monotonic elements in U: " << three_cell_monotonic_ratio << std::endl;
    std::cout << "Ratio of output_data elements >= 0.5 in three-cell monotonic regions: " << three_cell_monotonic_output_ratio << std::endl;
    std::cout << "Ratio of BVDselection elements == 1 in three-cell monotonic regions: " << three_cell_monotonic_bvd_ratio << std::endl;
    std::cout << "Ratio of matching elements in three-cell monotonic regions: " << three_cell_monotonic_match_ratio << std::endl;

    if (nx <= 10){
        // U、BVDselection、output_dataの計算領域内の要素を並べて表示
        std::cout << "U, BVDselection, output_data (scaled):" << std::endl;
        for (int i = ng; i < ng + nx; ++i) {
            int output_val = (output_data_2D[m][i] >= 0.5) ? 1 : 0;
            std::cout << U[m][i] << ", " << BVDselection[m][i] << ", " << output_val << ", " << output_data_2D[m][i] << std::endl;
        }

        // 単調解の場合に、隣り合う5セルの値、BVDselection、output_valの値を1セットとして横に並べて表示
        std::cout << "Monotonic regions:" << std::endl;
        for (int i = ng; i < ng + nx; ++i) {
            if ((U[m][i] - U[m][i - 1]) * (U[m][i + 1] - U[m][i]) > 0) {
                std::cout << "Cells " << i - 2 << " to " << i + 2 << ": ";
                for (int j = -2; j <= 2; ++j) {
                    if (i + j >= 0 && i + j < NX) {
                        int output_val = (output_data_2D[m][i + j] >= 0.5) ? 1 : 0;
                        std::cout << U[m][i + j] << ", " << BVDselection[m][i + j] << ", " << output_val << " | ";
                    }
                }
                std::cout << std::endl;
            }
        }
    }
    #endif

    return 0;
}