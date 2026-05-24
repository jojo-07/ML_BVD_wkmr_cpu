#include "header.hpp"

std::pair<double, double> P2(double U_m1, double U_c, double U_p1) {
    double UL = 1./6.*(-1.0 * U_m1 + 5.0 * U_c + 2.0 * U_p1);
    double UR = 1./6.*(2.0 * U_m1 + 5.0 * U_c - 1.0 * U_p1);
    return {UL, UR};
}

std::pair<double, double> MUSCL(double U_m1, double U_c, double U_p1) {
    if ((U_c - U_m1) * (U_p1 - U_c) > eps_MUSCL){
        double r = (U_c - U_m1) / (U_p1 - U_c);
        double dq = 0.5 * PHI(r) * (U_p1 - U_c);
        double UL = U_c + dq;
        double UR = U_c - dq;
        return {UL, UR};
    }
    else {
        return {U_c, U_c};
    }
}

double PHI(double r){
    #if MUSCL_limiter == 1
    return fmax(0.0, fmin(1.0, r));
    
    #elif MUSCL_limiter == 2
    return fmax(fmax(0.0,fmin(2.0*r,1.0)),fmin(r,2.0));
    
    #elif MUSCL_limiter == 3
    return (r + fabs(r)) / (1.0 + fabs(r));
    
    #else
    return 0.0;  // 未定義のMUSCL_limiterの場合は0を返す
    
    #endif
}

std::pair<double, double> WENO3(double U_m1, double U_c, double U_p1) {
    double d1,d2,beta1,beta2,alpha1,alpha2,w1,w2,UL1,UL2,UL,UR1,UR2,UR;
    double tauZ;
    
    d1 = 1.0 / 3.0, d2 = 2.0 / 3.0;
    beta1 = pow_int(U_c - U_m1, 2);
    beta2 = pow_int(U_p1 - U_c, 2);
    
    #if WENO_type == 1 // WENO-JS
    alpha1 = d1 / pow_int(eps_WENO3 + beta1, 2);
    alpha2 = d2 / pow_int(eps_WENO3 + beta2, 2);
    #elif WENO_type == 3 // WENO-Z
    tauZ = fabs(beta1 - beta2);
    alpha1 = d1 * (1.0 + tauZ / (beta1 + eps_WENO3));
    alpha2 = d2 * (1.0 + tauZ / (beta2 + eps_WENO3));
    #elif WENO_type == 10 // WENO-P
    tauZ = fabs(0.5 * (beta1 + beta2) - 0.25 * pow_int(U_p1 - U_m1, 2));
    alpha1 = d1 * (1.0 + tauZ / (beta1 + eps_WENO3));
    alpha2 = d2 * (1.0 + tauZ / (beta2 + eps_WENO3));
    #endif
    w1 = alpha1 / (alpha1 + alpha2);
    w2 = alpha2 / (alpha1 + alpha2);
    UL1 = -0.5 * U_m1 + 1.5 * U_c;
    UL2 = 0.5 * (U_c + U_p1);
    UL = w1 * UL1 + w2 * UL2;
    
    #if WENO_type == 1 // WENO-JS
    alpha1 = d1 / pow_int(eps_WENO3 + beta2, 2);
    alpha2 = d2 / pow_int(eps_WENO3 + beta1, 2);
    #elif WENO_type == 3 // WENO-Z
    alpha1 = d1 * (1.0 + tauZ / (beta2 + eps_WENO3));
    alpha2 = d2 * (1.0 + tauZ / (beta1 + eps_WENO3));
    #elif WENO_type == 10 // WENO-P
    alpha1 = d1 * (1.0 + tauZ / (beta2 + eps_WENO3));
    alpha2 = d2 * (1.0 + tauZ / (beta1 + eps_WENO3));
    #endif
    w1 = alpha1 / (alpha1 + alpha2);
    w2 = alpha2 / (alpha1 + alpha2);
    UR1 = 1.5 * U_c - 0.5 * U_p1;
    UR2 = 0.5 * (U_m1 + U_c);
    UR = w1 * UR1 + w2 * UR2;
    
    return {UL, UR};
}

std::pair<double, double> THINC(double U_m1, double U_c, double U_p1) {
    
    if ((U_c - U_m1) * (U_p1 - U_c) > eps_THINC){
        double qa = 0.5 * (U_p1 + U_m1);
        double qd = 0.5 * (U_p1 - U_m1);
        double alpha = (U_c - qa) / qd;
        double T2 = tanh(0.5 * alpha * beta);
        double UL = qa + qd * (T1 + T2 / T1) / (1.0 + T2);
        double UR = qa - qd * (T1 - T2 / T1) / (1.0 - T2);
        return {UL, UR};
    }
    else {
        return {U_c, U_c};
    }
}

double pow_int(double x, int n){
    
    double xn=x;
    for (int i=0;i<n-1;i++){
        xn=xn*x;
    }
    return xn;
}