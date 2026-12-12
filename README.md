# Lựa chọn SNP cho phân loại nguồn gốc địa sinh học

Project 1 — IT3150, Đại học Bách khoa Hà Nội.

- Sinh viên: Trần Lê Ngọc Tâm — 202416346.
- Giảng viên hướng dẫn: TS. Nguyễn Thị Thu Giang.

Đồ án lựa chọn panel SNP gọn cho bài toán phân loại AFR, AMR, EAS, EUR và SAS. Dữ liệu gồm 2.504 cá thể, 26 population, 55 SNP Kidd và 127 SNP Seldin khả dụng. Phương pháp kết hợp sàng lọc các cặp bằng MI, redundancy, thông tin tăng G và độ phủ tần số allele với đánh giá bằng XGBoost hoặc TabPFN trong inner cross-validation.

## Cấu trúc

```text
project.py                  Các lệnh kiểm tra và tổng hợp
src/                        Chuẩn hóa dữ liệu, runner và phân tích
config/                     Phụ thuộc TabPFN
data/
  processed/                Ma trận dosage, nhãn và danh sách marker
  encoding_schema/          REF/ALT của các SNP
  source_repo/              Snapshot dữ liệu gốc và manifest
results/
  week3/, week4/            Đối chứng phương pháp và ngân sách shortlist
  week6/, week7/            Hai công thức, K thích nghi và dự đoán OOF
  week8/                    SNP nổi bật, mức tăng theo marker và từng cặp
  provenance/               Cấu hình, split, panel và trace lưu dạng JSONL nén
  validation/               Kết quả kiểm tra
figures/                    Biểu đồ dùng trong báo cáo và slide
reports/Project1_IT3150/     Báo cáo và toàn bộ nguồn LaTeX
slides/                     Slide tổng hợp và các báo cáo quá trình
tests/                     Kiểm tra thuật toán và tính nhất quán
```

## Cài đặt

Dùng Python 3.12. Từ thư mục gốc:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

NumPy 2.1.3, pandas 2.3.3, scikit-learn 1.6.1 và XGBoost 3.0.5 là các phiên bản chấm điểm ở thí nghiệm shortlist 1024. Runner kiểm tra các phiên bản và SHA-256 của bộ máy chấm điểm để tránh trộn cache giữa các cấu hình.

Khi cần chạy đối chứng TabPFN, cài thêm:

```bash
python -m pip install -r config/requirements-tabpfn.txt
```

TabPFN dùng bản 2.0.9 và checkpoint classifier v2. Cung cấp đường dẫn checkpoint qua tham số `--weights`; các tùy chọn cụ thể xem bằng `--help` của runner. Bộ trọng số được tải theo quyền truy cập của người dùng, tách khỏi mã nguồn.

## Kiểm tra và tổng hợp từ kết quả lưu sẵn

```bash
python project.py verify
python project.py analyze
python project.py report
python project.py slides
```

`verify` kiểm tra dữ liệu, SHA-256 của bộ máy chấm điểm, accuracy và macro-F1 tính lại từ OOF, tính lồng nhau của panel và tổng gain theo bước. Lệnh này cũng chạy 37 kiểm tra logic, dùng các bộ chấm điểm giả trong những kiểm tra đường greedy. Những lệnh tổng hợp trên đọc dữ liệu và dự đoán đã lưu, không fit classifier.

`analyze` tạo các bảng trong `results/week8/`, xếp SNP theo tổng tăng ròng của những bước chứa chúng, tổng hợp nhóm marker có loại phần giao nhau và vẽ biểu đồ. `snp_gain_ranking.csv` ghi số bước tăng/hòa/giảm, số lượt đúng tăng ròng và giá trị quy đổi OOF; `highlighted_snp_groups.csv` tính mỗi bước một lần trong nhóm SNP nổi bật. Hai SNP trong một cặp cùng chia sẻ kết quả của bước, nên tổng giữa các hàng SNP có phần giao nhau. Đầu vào nằm trong `results/week8/inputs/`: dự đoán ở các bước cần so sánh, dự đoán panel 1 pp, trace và danh sách đặc trưng. Manifest SHA-256 đi cùng các đầu vào này.

`report` cần pdfLaTeX với hỗ trợ tiếng Việt T5, babel Vietnamese, Latin Modern, TikZ, booktabs, algorithm và siunitx. Có thể đưa `main.tex`, `chapters/` và `images/` trong `reports/Project1_IT3150/` lên Overleaf, rồi biên dịch `main.tex` ba lần. `slides` tạo PowerPoint bằng python-pptx; PDF slide có thể xuất bằng PowerPoint hoặc LibreOffice.

## Các runner thực nghiệm

| Giai đoạn | Mã nguồn | Mục đích |
|---|---|---|
| Chuẩn hóa | `src/prepare_data.py` | Trích marker, đối chiếu sample và hướng allele |
| Thăm dò | `src/experiment.py`, `src/quick_experiment.py` | So các cách chọn trên train/validation/test |
| Đối chứng | `src/week3_cv.py` | Top MI, mRMR, greedy đơn và cặp; nested CV |
| Shortlist | `src/week4_experiment.py` | So ngân sách 128 và 256, 5 seed |
| Công thức | `src/week6_experiment.py` | Shortlist 1024, công thức cũ/mới, delta 1 pp |
| Ngưỡng | `src/week7_experiment.py` | Tiếp tục đường chọn đến delta 0,5 pp |
| Ablation | `src/week7_attribution.py` | Đo thay đổi khi bỏ từng SNP khỏi panel 1 pp |
| Thống kê | `src/week8_statistics.py` | Ghép panel, đếm đổi dự đoán và phân rã gain |

Các runner có `--help` cho thư mục dữ liệu, đầu ra, seed và worker. Khi chạy một thực nghiệm mới, chọn thư mục đầu ra riêng. Thí nghiệm ngưỡng 0,5 pp dùng đầu ra gốc của runner 1 pp làm `--parent`, gồm cache subset trên cùng split. Nếu chạy lại từ đầu, thực hiện runner 1 pp trước để tạo cache này. Bản nộp lưu các kết quả khoa học cần đối chiếu; cache SQLite và bản tải xuống lặp được lược bỏ.

## Kết quả chính

Trung bình OOF qua năm seed, công thức mới ở ngưỡng inner 0,5 pp:

| Panel | K trung bình | Giảm số SNP | Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|
| Kidd-55 | 16,00 | 70,9% | 94,832% | 93,660% |
| Seldin-127 | 41,44 | 67,4% | 91,717% | 90,177% |

XGBoost full đạt accuracy 96,222% và 94,593%; TabPFN full đạt 97,444% và 97,053%, tương ứng Kidd và Seldin. Từ ngưỡng 1 xuống 0,5 pp, accuracy của công thức mới tăng 0,391 pp và 0,575 pp. Phân tích các bước thêm cặp khớp với mức tăng ròng 49 và 72 lượt dự đoán đúng qua năm lần OOF. Cohort được dùng chung giữa các seed; SD mô tả biến thiên theo phép chia.

Trên Kidd, hai bước chứa rs12913832 tăng ròng 18 lượt đúng, chiếm 36,7% phần tăng chung; các SNP đi cùng là rs4918664 và rs3823159. Trên Seldin, các bước chứa rs4984913, rs12130799 hoặc rs12544346 tăng ròng 38 lượt, chiếm 52,8% sau khi tính mỗi bước một lần. Mức tăng được đo cho bước thêm cặp và fit lại classifier trong panel cụ thể. Những rsID này là ứng viên để tiếp tục kiểm tra riêng từng marker.

Nguồn dữ liệu: snapshot `Linh126-minari/Project1_HUST_2026`, commit `cd84b3e2`; manifest và file gốc được lưu trong `data/source_repo/`.
