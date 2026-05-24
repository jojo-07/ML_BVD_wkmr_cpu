#ifndef HEADER_HPP
#define HEADER_HPP

#include <iostream>
#include <vector>
#include <random>
#include <iomanip>
#include <algorithm>
#include <fstream>
#include <utility>
#include <chrono>  // 追加
#include <tuple>
#include <string>
#include <onnxruntime_cxx_api.h>
#ifndef CPU_ONLY
// #include <cuda_provider_factory.h>  // CUDAプロバイダーのインクルード
#endif

// スキームの種類を指定 (1: MUSCL, 2: THINC, 3: MUSCL-THINC-BVD, 4: deepMTBVD, 5: MTBVDとdeepMTBVDを比較, 6: MUSCLとTHINCを比較
// 11: WENO3, 12: WENO3-THINC-BVD, 13: deepWTBVD, 14: WTBVDとdeepWTBVDを比較)
#define scheme 12
#define MTBVD_type 2
#define MUSCL_limiter 3
#define WENO_type 10
#define eps 1.0e-15
#define eps_MUSCL 1.0e-8
#define eps_THINC 1.0e-8
#define eps_MTBVD 1.0e-8
#define eps_WENO3 1.0e-8
#define eps_WTBVD 1.0e-8
#define num_var 1

#define input_num 5 // モデルの入力変数の数

const double beta = 1.6;
const double T1 = tanh(0.5 * beta);

extern const int ng;
extern const int nx;
extern const int loop;
extern const int NX;
extern Ort::Env env;
extern std::unique_ptr<Ort::Session> session;
extern std::string input_name;
extern std::string output_name;

std::pair<double, double> P2(double U_left, double U_center, double U_right);
std::pair<double, double> MUSCL(double U_left, double U_center, double U_right);
double PHI(double r);
std::pair<double, double> THINC(double U_left, double U_center, double U_right);
std::pair<double, double> WENO3(double U_left, double U_center, double U_right);
double pow_int(double x, int n);

using std::vector;
typedef vector<int> vec1i;
typedef vector<vec1i> vec2i;
typedef vector<float> vec1f;
typedef vector<vec1f> vec2f;
typedef vector<double> vec1d;
typedef vector<vec1d> vec2d;
typedef vector<vec2d> vec3d;

void reconstruction_MUSCL(const vec2d& U, vec2d& VL, vec2d& VR);
void reconstruction_WENO3(const vec2d& U, vec2d& VL, vec2d& VR);
void reconstruction_THINC(const vec2d& U, vec2d& VL, vec2d& VR);
void reconstruction_MTBVD(const vec2d& U, vec2d& VL, vec2d& VR, vec2d& VL2, vec2d& VR2, vec3d& TBV);
void reconstruction_MTBVD2(const vec2d& U, vec2d& VL, vec2d& VR, vec2d& VL2, vec2d& VR2, vec2i& BVDselection);
void reconstruction_deepMTBVD(const vec2d& U, vec2d& VL, vec2d& VR, vec1f& input_data, vec1f& output_data);
void reconstruction_WTBVD(const vec2d& U, vec2d& VL, vec2d& VR, vec2d& VL2, vec2d& VR2, vec2i& BVDselection);
void reconstruction_deepWTBVD(const vec2d& U, vec2d& VL, vec2d& VR, vec1f& input_data, vec1f& output_data);
void initializeModel();

void save_to_csv(const vec2d& U, const vec2d& VL, const vec2d& VR, double dx, const std::string& filename);
void save_to_csv2(const vec2d& U, const vec2d& VL, const vec2d& VR, const vec2d& VL2, const vec2d& VR2, double dx, const std::string& filename);

#endif // HEADER_HPP