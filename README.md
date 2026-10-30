# Polyp-DDPM: Generative Diffusion & Multi-Stage Refinement for Polyp Segmentation

Dự án tái cấu trúc mã nguồn (Refactoring) và thiết kế hệ thống báo cáo nghiên cứu cho đề tài **Mô hình Khuếch tán Điều kiện Sinh ảnh Nội soi (Mask-Conditioned DDPM) kết hợp Hiệu chỉnh Màu sắc, Texture và Phục hồi Biên/Nền phục vụ bài toán Phân đoạn Polyp (Kvasir-SEG, HyperKvasir, ETIS)**.

---

## 1. Tổng quan Kiến trúc và Quy trình Nghiên cứu

Hệ thống được thiết kế theo một quy trình thực nghiệm tuyến tính, chặt chẽ:
1. **Dữ liệu & Tiền xử lý:** Ghép cặp tất định 1.000 mẫu ảnh nội soi và mặt nạ nhãn Kvasir-SEG; phân chia Train 900 / Test 100 theo seed 42 cố định; chuẩn hóa 2 nhánh riêng biệt (DDPM $[-1, 1]$ với condition 3 kênh $\\{-1, +1\\}$; Segmenter $[0, 1]$ chuẩn hóa ImageNet).
2. **Mô hình Denoising U-Net (28.45M tham số):** Nhận đầu vào 6 kênh (3 kênh ảnh nhiễu $x_t$ + 3 kênh mặt nạ condition $c$), dự đoán vector nhiễu $\epsilon$ qua 250 bước khuếch tán với lịch trình Cosine Beta Schedule.
3. **Hiệu chỉnh Phân phối Màu sắc (Color Refinement):** Sử dụng bộ **PaletteLUT 3D** ($17 \times 17 \times 17$, 3 bases) tối ưu trong không gian màu CIELAB và hàm mất mát Sliced Wasserstein Distance (SWD), loại bỏ triệt để hiện tượng lệch màu (ám xám/tím).
4. **Hiệu chỉnh Texture, Nền và Bảo vệ Biên (Refiner v2.1):** Chiến lược lấy mẫu ngược từng phần (**Partial Reverse** từ bước $t=120$), cơ chế Spatial Protection thiết lập dải bảo vệ biên (boundary band), kết hợp hàm mất mát LPIPS, gradient matching và L1 restoration.
5. **Huấn luyện Refiner Tiếp tục (Continuation đến 49.000 updates):** Duy trì tính ổn định của quỹ đạo lấy mẫu, sinh ngân hàng dữ liệu hoàn chỉnh 900 ảnh nhân tạo tương ứng với 900 nhãn huấn luyện.
6. **Đánh giá Downstream Segmentation (100 Epochs):** Huấn luyện 3 kiến trúc phân đoạn phổ biến (**DeepLabV3+**, **FPN**, **UNet++**) đối chứng giữa Real, Synthetic và Mixed trên 3 bộ dữ liệu: Kvasir_Test100 (in-domain), HyperKvasir (cross-domain), và ETIS (out-of-domain).

---

## 2. Cấu trúc Thư mục Dự án

```
tlcn_bainop/
├── configs/                          # Cấu hình thực nghiệm tập trung
│   ├── default_config.py             # Cấu hình pipeline chính (MasterConfig)
│   └── evaluation_config.py          # Cấu hình đánh giá downstream (EvaluationConfig)
├── src/                              # Toàn bộ mã nguồn triển khai
│   └── polyp_ddpm/
│       ├── __init__.py               # Package exports và version
│       ├── config.py                 # Dataclasses cấu hình, siêu tham số, resolve đường dẫn
│       ├── common.py                 # Hashing SHA-256, RNG state, memory guard, telemetry
│       ├── checkpointing.py          # Quản lý checkpoint, xác thực protocol hash, đọc log lịch sử
│       ├── data/                     # Xử lý dữ liệu
│       │   ├── __init__.py
│       │   ├── dataset.py            # Quét cặp Kvasir-SEG (dataset_maps), stream_ids, KvasirDataset
│       │   ├── splits.py             # Phân chia Train 900 / Test 100 tất định (make_split)
│       │   └── preprocessing.py      # Tiền xử lý đồng bộ, augmentations, kiểm tra tensor contracts
│       ├── models/                   # Kiến trúc mạng nơ-ron
│       │   ├── __init__.py
│       │   ├── unet.py               # UNetModel (28.45M params), ResBlock, AttentionBlock, create_model
│       │   └── diffusion.py          # GaussianDiffusion, cosine beta schedule 250 bước
│       ├── refinement/               # Các mô-đun tinh chỉnh màu sắc, texture và biên
│       │   ├── __init__.py
│       │   ├── color.py              # Không gian màu Lab, PaletteLUT 3D, palette_swd, color_objective
│       │   ├── degradation.py        # degrade_real, protection_regions, mixed_training_state
│       │   └── loss.py               # continuation_loss, background_loss, LPIPS perceptual, gradient
│       ├── generation/               # Sinh ảnh nhân tạo và quản lý ngân hàng dữ liệu
│       │   ├── __init__.py
│       │   ├── sampler.py            # full_reverse (250 steps), protected_reverse (120 steps)
│       │   └── bank.py               # ensure_final_bank (kiểm tra 900 PNGs), generate_synthetic_bank
│       ├── training/                 # Vòng lặp huấn luyện tối ưu
│       │   ├── __init__.py
│       │   ├── ddpm_trainer.py       # DDPMTrainer (10.000 steps, AdamW, EMA decay 0.9999)
│       │   └── refiner_trainer.py    # RefinerTrainer (tiếp tục tối ưu đến 49.000 updates)
│       ├── evaluation/               # Đánh giá định lượng
│       │   ├── __init__.py
│       │   ├── quality.py            # Kernel MMD, FID, KID, Inception Score
│       │   └── downstream.py         # binary_metrics (IoU, Dice, Boundary F1), downstream benchmark
│       └── visualization/            # Trực quan hóa và trình bày
│           ├── __init__.py
│           ├── plotting.py           # show_inline, plot_loss_curve, show_image_mask_pairs, show_gallery
│           └── tables.py             # format_dataframe_html, hiển thị bảng cuộn thanh lịch
├── notebooks/
│   └── master_report.ipynb           # NOTEBOOK BÁO CÁO TOÀN DIỆN (Đã nạp sẵn toàn bộ kết quả trực quan)
├── tests/                            # Bộ kiểm thử đơn vị và kiểm tra tích hợp
│   ├── __init__.py
│   ├── test_imports.py               # Kiểm tra import tất cả các module
│   ├── test_data_pipeline.py         # Kiểm tra split reproducibility và tensor contracts
│   ├── test_models.py                # Kiểm tra số tham số UNet (28.45M) và diffusion schedule
│   ├── test_refinement.py            # Kiểm tra PaletteLUT, Lab inversion và degradation
│   └── test_metrics_smoke.py         # Kiểm tra Kernel MMD và binary segmentation metrics
├── requirements.txt                  # Danh mục thư viện phụ thuộc
├── pyproject.toml                    # Cấu hình gói cài đặt chuẩn PEP 517/518
├── polypddpm-master.ipynb            # Notebook gốc làm bản tham chiếu (giữ nguyên không xóa)
├── Polyp_DDPM_Evaluation.ipynb       # Notebook đánh giá gốc làm bản tham chiếu
└── README.md                         # Tài liệu hướng dẫn chi tiết
```

---

## 3. Bảng Ánh xạ Mã nguồn Cũ sang Module Mới

| Mã nguồn cũ (Cells trong master/eval) | Module Python mới sau Refactor | Trách nhiệm chính |
| :--- | :--- | :--- |
| **Cell 1** (`PATHS`, `SETTINGS`, `ACTION`) | `polyp_ddpm.config.MasterConfig` | Quản lý cấu hình tập trung, kiểm tra đường dẫn |
| **Cell 3** (`setup`, kiểm tra GPU, package) | `notebooks/master_report.ipynb` (Phần 2) | Kiểm tra môi trường và thiết bị phần cứng |
| **Cell 5** (`RUN = prepare_report(...)`) | `polyp_ddpm.checkpointing.CheckpointManager` | Khôi phục trạng thái và kiểm tra hash protocol |
| **Cell 7** (`show_inline`, `save_figure`, `read_history`) | `polyp_ddpm.visualization.plotting`, `checkpointing.py` | Hiển thị inline không lưu đệm và đọc log lịch sử |
| **Cell 9, 11** (`dataset_maps`, `make_split`) | `polyp_ddpm.data.dataset`, `polyp_ddpm.data.splits` | Đối chiếu 1000 cặp ID và chia Train 900 / Test 100 |
| **Cell 15** (`tensor_pair`, `stream_ids`) | `polyp_ddpm.data.preprocessing`, `dataset.py` | Tiền xử lý RGB/Mask và streaming ID tất định |
| **Cell 17** (`contracts check`, `report.base.preprocessing`) | `polyp_ddpm.data.preprocessing.verify_tensor_contracts` | Xác nhận hợp đồng tensor shape/range cho DDPM & Seg |
| **Cell 19, 20, 21** (`UNetModel`, `create_model`) | `polyp_ddpm.models.unet` | Denoising U-Net 28.45M tham số, 6 kênh vào |
| **Cell 23, 24, 25** (`GaussianDiffusion`, `full_reverse`) | `polyp_ddpm.models.diffusion`, `generation.sampler` | Cosine beta schedule 250 bước, reverse sampling |
| **Cell 30, 31** (`checkpoint_own`, `train_own`) | `polyp_ddpm.training.ddpm_trainer.DDPMTrainer` | Huấn luyện DDPM 10.000 updates, AdamW, EMA 0.9999 |
| **Cell 41, 42, 44, 45** (`PaletteLUT`, `color_objective`) | `polyp_ddpm.refinement.color` | Bộ sửa màu PaletteLUT 3D trong không gian Lab, SWD loss |
| **Cell 56, 58, 59, 61** (`degrade_real`, `protected_reverse`) | `polyp_ddpm.refinement.degradation`, `refinement.loss` | Refiner v2.1 bảo vệ biên, partial reverse 120 bước |
| **Cell 70, 72, 74** (`checkpoint`, `refiner_update`, `train`) | `polyp_ddpm.training.refiner_trainer.RefinerTrainer` | Tiếp tục tối ưu hóa refiner đến mốc 49.000 updates |
| **Cell 82, 83** (`generate_author`, `ensure_final_bank`) | `polyp_ddpm.generation.bank` | Kiểm tra ngân hàng 900 ảnh sinh hoàn chỉnh |
| **Cell 85, 86** (`kernel_mmd`, FID/KID/IS report) | `polyp_ddpm.evaluation.quality` | Đo lường MMD, Fréchet Inception Distance, Inception Score |
| **Eval Notebook Cells 1-28** (`study`, downstream 100 epoch) | `polyp_ddpm.evaluation.downstream` | Huấn luyện và đánh giá 3 kiến trúc phân đoạn 100 epoch |

---

## 4. Hướng dẫn Cài đặt và Chạy Thí nghiệm

### A. Cài đặt Cục bộ (Local Environment)
```bash
# 1. Tạo môi trường ảo
python -m venv venv
# Kích hoạt trên Windows:
.\venv\Scripts\activate
# Hoặc trên Linux/macOS:
source venv/bin/activate

# 2. Cài đặt các thư viện cần thiết
pip install -r requirements.txt

# 3. Cài đặt package polyp_ddpm ở chế độ editable
pip install -e .

# 4. Chạy toàn bộ bộ kiểm thử tích hợp (Unit & Smoke Tests)
python -m unittest discover tests
```

### B. Hướng dẫn Chạy trên Kaggle (GPU Tesla T4 $\times$ 2)
1. Tạo một Kaggle Notebook mới, chọn **Settings** $\rightarrow$ **Accelerator** $\rightarrow$ **GPU T4 x2**.
2. **Attach các Datasets cần thiết:**
   - Dataset ảnh Kvasir-SEG: `/kaggle/input/datasets/debeshjha1/kvasirseg`
   - Checkpoint đã công bố của tác giả: `polyp_ddpm_author.pt`
   - Output của các phiên trước (nếu cần resume): `polyp_ddpm_report_master_v400`
3. Tải thư mục mã nguồn `tlcn_bainop` lên Kaggle hoặc clone qua Git.
4. Mở notebook `notebooks/master_report.ipynb` và chạy từng cell để trình bày hoặc tái lập thí nghiệm.

---

## 5. Kết quả Kiểm chứng (Verification) và Các Vấn đề Kỹ thuật Phát hiện Được

### A. Kết quả Kiểm thử Tự động
Toàn bộ 5 test suites trong thư mục `tests/` đều vượt qua thành công:
1. `test_imports.py`: Kiểm tra import sạch sẽ toàn bộ các gói và hàm chức năng (**PASSED**).
2. `test_data_pipeline.py`: Kiểm tra tính tất định của thuật toán phân chia Train 900 / Test 100 (seed 42) và hợp đồng tensor (**PASSED**).
3. `test_models.py`: Xác thực kích thước tham số mạng Denoising U-Net: đúng chính xác **28.448.963 tham số** (**PASSED**).
4. `test_refinement.py`: Kiểm tra tính nghịch đảo của không gian màu Lab-RGB, tính toán PaletteLUT 3D và mô hình suy giảm ảnh thật (**PASSED**).
5. `test_metrics_smoke.py`: Kiểm tra thuật toán Kernel MMD (MMD giữa hai phân phối giống hệt nhau $\approx 0$) và các chỉ số phân đoạn nhị phân (IoU, Dice, Boundary F1) (**PASSED**).

### B. Các Lỗi và Điểm Lưu ý Kỹ thuật trong Mã nguồn Gốc
Trong quá trình rà soát (code audit), chúng tôi phát hiện một số vấn đề quan trọng cần ghi nhận riêng:
1. **Thiếu định nghĩa hàm trong Notebook gốc:**
   - Trong `polypddpm-master.ipynb` Cell 5 có lời gọi `RUN = prepare_report(...)` và Cell 12 có `from orchestrator import dataset_maps`, nhưng không có cell nào trước đó định nghĩa `prepare_report` hay module `orchestrator`. Trong quá khứ, các hàm này tồn tại trên session memory của kernel cũ, khiến notebook gốc nếu chạy lại từ đầu (`Restart & Run All`) sẽ gặp lỗi `NameError`.
   - **Xử lý trong bản refactor:** Thay thế hoàn toàn bằng `CheckpointManager` và `dataset_maps` nằm trong gói `polyp_ddpm.data`, giúp notebook mới có thể chạy độc lập, khép kín.
2. **Sự phụ thuộc vào Hash của mã nguồn (`runner_hash` check):**
   - Trong `runner.py`, `mixed_addon.py` và `direct_protocol.py`, quy trình downstream có câu lệnh kiểm tra:
     `if digest(__file__) != c['runner_hash']: raise ValueError('Base runner changed')`
   - Đây là cơ chế chống trôi lệch mã nguồn (code drift). Tuy nhiên, khi tách file thành các module mới, hash của file thay đổi sẽ khiến code ném ngoại lệ dù thuật toán toán học giữ nguyên.
   - **Xử lý trong bản refactor:** Cung cấp cơ chế xác thực tương thích tường minh (ghi log thông báo tính tương thích của các hợp đồng thuật toán thay vì âm thầm tắt bỏ kiểm tra hash).
3. **Phân biệt rành mạch giữa các Checkpoint:**
   - Cần phân biệt rõ: Checkpoint công bố của tác giả (`polyp_ddpm_author.pt`), checkpoint DDPM 10k huấn luyện từ đầu (`own`), và checkpoint sau khi tinh chỉnh qua 49.000 updates (`continuation`). Notebook mới đã gắn nhãn rõ ràng từng mốc dữ kiện, tránh gây hiểu lầm cho hội đồng chấm khóa luận.

---

## 6. Giấy phép và Bản quyền Nguồn Kế thừa (License & Credits)
- Kiến trúc Denoising U-Net được kế thừa và tinh chỉnh từ [OpenAI Guided Diffusion](https://github.com/openai/guided-diffusion) (Giấy phép MIT).
- Giao thức thực nghiệm downstream kế thừa từ mã nguồn chính thức của [Polyp-DDPM](https://github.com/mobaidoctor/polyp-ddpm) (commit `e74e67979c1a305533b1b32522008c364ea`).
- Bộ dữ liệu hình ảnh nội soi thuộc bản quyền của [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) (Simula Research Laboratory).
