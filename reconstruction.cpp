#include "header.hpp"

void reconstruction_MUSCL(const vec2d& U, vec2d& VL, vec2d& VR) {
    for (int m = 0; m < num_var; ++m){
        for (int i = ng - 1; i < nx + ng + 1; ++i) {
            double u_left = U[m][i - 1];
            double u_center = U[m][i];
            double u_right = U[m][i + 1];
            std::tie(VL[m][i + 1], VR[m][i]) = MUSCL(u_left, u_center, u_right);
        }
    }
}

void reconstruction_WENO3(const vec2d& U, vec2d& VL, vec2d& VR) {
    for (int m = 0; m < num_var; ++m){
        for (int i = ng - 1; i < nx + ng + 1; ++i) {
            double u_left = U[m][i - 1];
            double u_center = U[m][i];
            double u_right = U[m][i + 1];
            std::tie(VL[m][i + 1], VR[m][i]) = WENO3(u_left, u_center, u_right);
        }
    }
}

void reconstruction_THINC(const vec2d& U, vec2d& VL, vec2d& VR) {
    for (int m = 0; m < num_var; ++m){
        for (int i = ng - 1; i < nx + ng + 1; ++i) {
            double u_left = U[m][i - 1];
            double u_center = U[m][i];
            double u_right = U[m][i + 1];
            std::tie(VL[m][i + 1], VR[m][i]) = THINC(u_left, u_center, u_right);
        }
    }
}

void reconstruction_MTBVD(const vec2d& U, vec2d& VL, vec2d& VR, vec2d& VL2, vec2d& VR2, vec3d& TBV) {
    
    // ループの範囲を調整して連続的なメモリアクセスを確保
    for (int m = 0; m < num_var; ++m){
        for (int i = ng - 2; i < nx + ng + 2; ++i) {
            double u_left = U[m][i - 1];
            double u_center = U[m][i];
            double u_right = U[m][i + 1];
            
            // セル境界値を計算
            std::tie(VL[m][i + 1], VR[m][i]) = MUSCL(u_left, u_center, u_right);
            std::tie(VL2[m][i + 1], VR2[m][i]) = THINC(u_left, u_center, u_right);
        }
    }
    
    for (int m = 0; m < num_var; ++m) {
        for (int i=ng-1;i<nx+ng+1;++i){
            TBV[0][m][i] = fabs(VL[m][i] - VR[m][i]) + fabs(VL[m][i + 1] - VR[m][i + 1]);
            TBV[1][m][i] = fabs(VL2[m][i] - VR2[m][i]) + fabs(VL2[m][i + 1] - VR2[m][i + 1]);
        }
    }
    
    for (int m = 0; m < num_var; ++m) {
        for (int i = ng - 1; i < nx + ng + 1; ++i) {
            if (TBV[1][m][i] < TBV[0][m][i]) {
                VL[m][i + 1] = VL2[m][i + 1];
                VR[m][i] = VR2[m][i];
            }
        }
    }
}

void reconstruction_MTBVD2(const vec2d& U, vec2d& VL, vec2d& VR, vec2d& VL2, vec2d& VR2, vec2i& BVDselection) {
    
    // ループの範囲を調整して連続的なメモリアクセスを確保
    for (int m = 0; m < num_var; ++m) {
        for (int i = ng - 2; i < nx + ng + 2; ++i) {
            double u_left = U[m][i - 1];
            double u_center = U[m][i];
            double u_right = U[m][i + 1];
            
            // セル境界値を計算
            std::tie(VL[m][i + 1], VR[m][i]) = MUSCL(u_left, u_center, u_right);
            std::tie(VL2[m][i + 1], VR2[m][i]) = THINC(u_left, u_center, u_right);
        }
    }
    
    double TBV_MUSCL, TBV_THINC;
    for (int m = 0; m < num_var; ++m) {
        for (int i = ng - 1; i < nx + ng + 1; ++i) {
            TBV_MUSCL = fabs(VL[m][i] - VR[m][i]) + fabs(VL[m][i + 1] - VR[m][i + 1]);
            TBV_THINC = fabs(VL2[m][i] - VR2[m][i]) + fabs(VL2[m][i + 1] - VR2[m][i + 1]);
            if (TBV_THINC < TBV_MUSCL) {
                BVDselection[m][i] = 1;
            } else {
                BVDselection[m][i] = 0;
            }
        }
    }
    
    for (int m = 0; m < num_var; ++m) {
        for (int i = ng - 1; i < nx + ng + 1; ++i) {
            if (BVDselection[m][i] == 1) {
                VL[m][i + 1] = VL2[m][i + 1];
                VR[m][i] = VR2[m][i];
            }
        }
    }
}

void reconstruction_WTBVD(const vec2d& U, vec2d& VL, vec2d& VR, vec2d& VL2, vec2d& VR2, vec2i& BVDselection) {
    
    // ループの範囲を調整して連続的なメモリアクセスを確保
    for (int m = 0; m < num_var; ++m) {
        for (int i = ng - 2; i < nx + ng + 2; ++i) {
            double u_left = U[m][i - 1];
            double u_center = U[m][i];
            double u_right = U[m][i + 1];
            
            // セル境界値を計算
            std::tie(VL[m][i + 1], VR[m][i]) = WENO3(u_left, u_center, u_right);
            std::tie(VL2[m][i + 1], VR2[m][i]) = THINC(u_left, u_center, u_right);
        }
    }
    
    double TBV_WENO3, TBV_THINC;
    for (int m = 0; m < num_var; ++m) {
        for (int i = ng - 1; i < nx + ng + 1; ++i) {
            TBV_WENO3 = fabs(VL[m][i] - VR[m][i]) + fabs(VL[m][i + 1] - VR[m][i + 1]);
            TBV_THINC = fabs(VL2[m][i] - VR2[m][i]) + fabs(VL2[m][i + 1] - VR2[m][i + 1]);
            if (TBV_THINC < TBV_WENO3) {
                BVDselection[m][i] = 1;
            } else {
                BVDselection[m][i] = 0;
            }
        }
    }
    
    for (int m = 0; m < num_var; ++m) {
        for (int i = ng - 1; i < nx + ng + 1; ++i) {
            if (BVDselection[m][i] == 1) {
                VL[m][i + 1] = VL2[m][i + 1];
                VR[m][i] = VR2[m][i];
            }
        }
    }
}