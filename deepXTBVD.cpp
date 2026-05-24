#include "header.hpp"

void reconstruction_deepMTBVD(const vec2d& U, vec2d& VL, vec2d& VR, vec1f& input_data, vec1f& output_data) {
    // 入力データの準備
    for (int m = 0; m < num_var; ++m) {
        int base_idx = m * (nx + 2) * input_num;  // 事前に計算して変数に格納
        for (int i = -1; i < nx + 1; ++i) {
            int idx = base_idx + input_num * (i + 1);  // 事前に計算したbase_idxを使用
            double u_min = std::min({U[m][i + ng - 2], U[m][i + ng - 1], U[m][i + ng], U[m][i + ng + 1], U[m][i + ng + 2]});
            double u_max = std::max({U[m][i + ng - 2], U[m][i + ng - 1], U[m][i + ng], U[m][i + ng + 1], U[m][i + ng + 2]});
            double u_range = u_max - u_min;

            if (u_range > eps_MTBVD) {
                input_data[idx + 0] = (U[m][i + ng - 2] - u_min) / u_range;
                input_data[idx + 1] = (U[m][i + ng - 1] - u_min) / u_range;
                input_data[idx + 2] = (U[m][i + ng] - u_min) / u_range;
                input_data[idx + 3] = (U[m][i + ng + 1] - u_min) / u_range;
                input_data[idx + 4] = (U[m][i + ng + 2] - u_min) / u_range;
            } else {
                input_data[idx + 0] = 0.0f;
                input_data[idx + 1] = 0.0f;
                input_data[idx + 2] = 0.0f;
                input_data[idx + 3] = 0.0f;
                input_data[idx + 4] = 0.0f;
            }

            // i-1, i, i+1の分布が単調か非単調かを判定
            #if input_num == 6
            input_data[idx + 5] = ((U[m][i + ng] - U[m][i + ng - 1]) * (U[m][i + ng + 1] - U[m][i + ng]) > eps_MTBVD) ? 1.0f : 0.0f;
            #endif
        }
    }

    #ifdef CPU_ONLY
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    #else
    Ort::MemoryInfo memory_info("Cuda", OrtDeviceAllocator, 0, OrtMemTypeDefault);
    #endif
    
    // ONNXランタイムの入力テンソルを作成
    std::array<int64_t, 2> input_shape{num_var * (nx + 2), input_num};  // 修正
    std::array<int64_t, 2> output_shape{num_var * (nx + 2), 1};  // 修正
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(memory_info, input_data.data(), input_data.size(), input_shape.data(), input_shape.size());
    Ort::Value output_tensor = Ort::Value::CreateTensor<float>(memory_info, output_data.data(), output_data.size(), output_shape.data(), output_shape.size());

    // 推論を実行
    // デバッグ出力
    // std::cout << "Input Name: " << input_name << std::endl;
    // std::cout << "Output Name: " << output_name << std::endl;
    const char* input_name_c = input_name.c_str();
    const char* output_name_c = output_name.c_str();
    session->Run(Ort::RunOptions{nullptr}, &input_name_c, &input_tensor, 1, &output_name_c, &output_tensor, 1);

    // 推論結果に基づいて再構築
    for (int m = 0; m < num_var; ++m) {
        for (int i = ng - 1; i < nx + ng + 1; ++i) {
            double u_left = U[m][i - 1];
            double u_center = U[m][i];
            double u_right = U[m][i + 1];

            if (output_data[m * (nx + 2) + i - (ng - 1)] < 0.5) {
                std::tie(VL[m][i + 1], VR[m][i]) = MUSCL(u_left, u_center, u_right);
            } else {
                std::tie(VL[m][i + 1], VR[m][i]) = THINC(u_left, u_center, u_right);
            }
        }
    }
}

void reconstruction_deepWTBVD(const vec2d& U, vec2d& VL, vec2d& VR, vec1f& input_data, vec1f& output_data) {
    // 入力データの準備
    for (int m = 0; m < num_var; ++m) {
        int base_idx = m * (nx + 2) * input_num;  // 事前に計算して変数に格納
        for (int i = -1; i < nx + 1; ++i) {
            int idx = base_idx + input_num * (i + 1);  // 事前に計算したbase_idxを使用
            double u_min = std::min({U[m][i + ng - 2], U[m][i + ng - 1], U[m][i + ng], U[m][i + ng + 1], U[m][i + ng + 2]});
            double u_max = std::max({U[m][i + ng - 2], U[m][i + ng - 1], U[m][i + ng], U[m][i + ng + 1], U[m][i + ng + 2]});
            double u_range = u_max - u_min;

            if (u_range > eps_MTBVD) {
                input_data[idx + 0] = (U[m][i + ng - 2] - u_min) / u_range;
                input_data[idx + 1] = (U[m][i + ng - 1] - u_min) / u_range;
                input_data[idx + 2] = (U[m][i + ng] - u_min) / u_range;
                input_data[idx + 3] = (U[m][i + ng + 1] - u_min) / u_range;
                input_data[idx + 4] = (U[m][i + ng + 2] - u_min) / u_range;
            } else {
                input_data[idx + 0] = 0.0f;
                input_data[idx + 1] = 0.0f;
                input_data[idx + 2] = 0.0f;
                input_data[idx + 3] = 0.0f;
                input_data[idx + 4] = 0.0f;
            }

            // i-1, i, i+1の分布が単調か非単調かを判定
            #if input_num == 6
            input_data[idx + 5] = ((U[m][i + ng] - U[m][i + ng - 1]) * (U[m][i + ng + 1] - U[m][i + ng]) > eps_MTBVD) ? 1.0f : 0.0f;
            #endif
        }
    }

    #ifdef CPU_ONLY
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    #else
    Ort::MemoryInfo memory_info("Cuda", OrtDeviceAllocator, 0, OrtMemTypeDefault);
    #endif
    
    // ONNXランタイムの入力テンソルを作成
    std::array<int64_t, 2> input_shape{num_var * (nx + 2), input_num};  // 修正
    std::array<int64_t, 2> output_shape{num_var * (nx + 2), 1};  // 修正
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(memory_info, input_data.data(), input_data.size(), input_shape.data(), input_shape.size());
    Ort::Value output_tensor = Ort::Value::CreateTensor<float>(memory_info, output_data.data(), output_data.size(), output_shape.data(), output_shape.size());

    // 推論を実行
    // デバッグ出力
    // std::cout << "Input Name: " << input_name << std::endl;
    // std::cout << "Output Name: " << output_name << std::endl;
    const char* input_name_c = input_name.c_str();
    const char* output_name_c = output_name.c_str();
    session->Run(Ort::RunOptions{nullptr}, &input_name_c, &input_tensor, 1, &output_name_c, &output_tensor, 1);

    // 推論結果に基づいて再構築
    for (int m = 0; m < num_var; ++m) {
        for (int i = ng - 1; i < nx + ng + 1; ++i) {
            double u_left = U[m][i - 1];
            double u_center = U[m][i];
            double u_right = U[m][i + 1];

            if (output_data[m * (nx + 2) + i - (ng - 1)] < 0.5) {
                std::tie(VL[m][i + 1], VR[m][i]) = WENO3(u_left, u_center, u_right);
            } else {
                std::tie(VL[m][i + 1], VR[m][i]) = THINC(u_left, u_center, u_right);
            }
        }
    }
}

void initializeModel(){
    // ONNXランタイムの初期化
    const std::string model_directory_path = "./onnx_model/";

    // const std::string model_name = "pyml_MTBVDData10_Net2_2000Epoch.onnx";
    // const std::string model_name = "pyml_MTBVDData10_Net_2000Epoch.onnx";
    // const std::string model_name = "pyml_MTBVDData10_Net_5000Epoch.onnx";
    // const std::string model_name = "pyml_MTBVDData10_Net44_5000Epoch.onnx";
    // const std::string model_name = "pyml_random_Net88_5000Epoch.onnx";
    // const std::string model_name = "pyml_randomseed1000_Net44_10000Epoch_WP3-T-BVD.onnx";
    const std::string model_name = "pyml_randomseed1000_Net544_10000Epoch_WP3-T-BVD.onnx";
    
    std::string model_path = model_directory_path + model_name;
    
    // Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "test");
    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(1);
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
    #ifndef CPU_ONLY
    // CUDAプロバイダーを追加
    Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_CUDA(session_options, 0));
    #endif
    session = std::make_unique<Ort::Session>(env, model_path.c_str(), session_options);
    
    // モデルから入力名と出力名を取得
    Ort::AllocatorWithDefaultOptions allocator;
    Ort::AllocatedStringPtr input_name_ptr = session->GetInputNameAllocated(0, allocator);
    Ort::AllocatedStringPtr output_name_ptr = session->GetOutputNameAllocated(0, allocator);
    input_name = input_name_ptr.get(); // 入力名へのポインタ
    output_name = output_name_ptr.get(); // 出力名へのポインタ

    // デバッグ出力
    // std::cout << "Input Name: " << input_name << std::endl;
    // std::cout << "Output Name: " << output_name << std::endl;
}