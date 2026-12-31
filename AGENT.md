# Quy tắc triển khai project và bài lab ML, DL, RL

Áp dụng khi phân tích đề, thiết kế, viết code, sửa lỗi và đánh giá thực nghiệm. Ưu tiên yêu cầu cụ thể của người dùng, đề bài, tiêu chí chấm và quy ước của project. Chỉ áp dụng những quy tắc phù hợp với phạm vi công việc.

**Nguyên tắc cốt lõi** — Với mỗi bước, xác định dữ liệu đi vào, phép xử lý, kết quả đi ra và thành phần sử dụng kết quả đó. Kiểm tra các bước kết nối được với nhau bằng một mẫu dữ liệu thật hoặc một lần tương tác ngắn.

## 01. Đọc đề và xác định tiêu chí hoàn thành

- Đọc đề, README, notebook, cấu hình và code liên quan trước khi sửa. Xác định phần đã làm đúng, phần còn thiếu và phần cần sửa.
- Tách từng yêu cầu thành một mục có thể kiểm tra. Ví dụ, yêu cầu “so sánh hai mô hình” cần hai kết quả trên cùng cách đánh giá, bảng so sánh và nhận xét dựa trên số liệu.
- Xác định loại bài toán, đầu vào, đầu ra, dữ liệu hoặc môi trường, thuật toán bắt buộc, metric và định dạng nộp bài.
- Nếu đề yêu cầu “tự cài đặt”, tự viết phần thuật toán được yêu cầu. Chỉ dùng thư viện để đối chiếu nếu đề cho phép.
- Nêu giả định khi thiếu chi tiết nhỏ. Chỉ hỏi lại khi thông tin còn thiếu làm thay đổi mục tiêu, tính đúng đắn hoặc sản phẩm phải nộp.

## 02. Thiết kế kiến trúc hệ thống (System Architecture)

Trước khi triển khai một pipeline mới, mô tả ngắn luồng dữ liệu và trách nhiệm của các thành phần. Với bài nhỏ, một đoạn Markdown trong notebook là đủ.

| Nhóm chức năng | Trách nhiệm | Kết quả bàn giao |
| --- | --- | --- |
| Data | Đọc, kiểm tra, biến đổi dữ liệu hoặc quản lý trải nghiệm | Dataset, batch hoặc transition hợp lệ |
| Model | Xây dựng, huấn luyện và đánh giá | Mô hình đã học, lịch sử học và metrics |
| Inference | Áp dụng quy trình đã học lên đầu vào mới | Dự đoán, cụm nếu thuật toán hỗ trợ, hoặc hành động |

**Interface** quy định cách các thành phần trao đổi dữ liệu. **Interaction** là vòng lặp tương tác giữa Agent và Environment trong RL. **Inference** là quá trình dùng mô hình để tạo đầu ra. Phân biệt ba khái niệm này khi thiết kế.

## 03. Chia module theo trách nhiệm

- Mỗi module đảm nhiệm một nhóm công việc liên quan. Có thể thay mô hình mà vẫn dùng lại phần đọc dữ liệu và đánh giá nếu giao diện tương thích.
- Để notebook hoặc chương trình chính điều phối thứ tự gọi. Đặt logic dùng lại ở một nơi, tránh sao chép cùng phép biến đổi cho train và inference.
- Truyền dữ liệu, cấu hình, model và environment qua tham số. Tránh phụ thuộc vào biến toàn cục hoặc một cell đã chạy ngoài thứ tự.
- Khi sửa một lỗi cục bộ, giữ nguyên các phần đang hoạt động và giao diện công khai nếu có thể.

## 04. Quy định Input → Processing → Output

Với mỗi hàm hoặc phương thức quan trọng, mô tả đầu vào, đầu ra, kiểu dữ liệu, shape, đơn vị và trạng thái bị thay đổi nếu có. Kiểm tra tại điểm chuyển giao giữa hai module.

| Ví dụ | Đầu vào | Xử lý | Đầu ra và nơi sử dụng |
| --- | --- | --- | --- |
| ML phân loại | Bảng đặc trưng đã chia tập | Fit bộ biến đổi trên train, transform từng tập | Ma trận cùng thứ tự cột cho model |
| DL phân loại ảnh | Batch ảnh dạng NCHW | Forward pass | Logits dạng [B, K] cho loss và bước dự đoán |
| RL rời rạc | Observation hiện tại | Policy chọn hành động | Action hợp lệ cho env.step(action) |

Trong ví dụ DL, B là số mẫu trong batch, K là số lớp. Khi thay đổi giao diện, rà soát cả bên tạo và bên nhận dữ liệu. Nếu hàm cập nhật model tại chỗ và trả về history, tiếp tục đánh giá chính model đã cập nhật.

## 05. Tổ chức pipeline theo 7 bước

Dùng bảng sau để thiết kế và kiểm tra độ đầy đủ. Có thể gộp, lặp hoặc bỏ bước ngoài phạm vi đề bài. Với RL trực tuyến, bước 5 lặp lại cả hoạt động thu thập dữ liệu ở bước 2.

| Bước | ML và DL trên dataset | RL | Kết quả cần kiểm tra |
| --- | --- | --- | --- |
| 1. Xác định bài toán | Target, đơn vị dự đoán, metric | Mục tiêu, reward, điều kiện thành công | Tiêu chí đánh giá rõ ràng |
| 2. Khảo sát đầu vào | Nguồn, schema, EDA | Environment, observation và action space | Một mẫu hoặc transition hợp lệ |
| 3. Chuẩn bị dữ liệu | Chia tập, preprocessing, features, batch | Xử lý observation, thiết lập cách thu thập và seed đánh giá | Đầu vào đúng định dạng |
| 4. Build | Khởi tạo estimator hoặc mạng | Khởi tạo Agent, policy, bảng hoặc mạng | Cấu hình và kích thước đầu vào, đầu ra tương thích |
| 5. Train | Fit hoặc lặp theo batch và epoch | Chọn action, nhận phản hồi, cập nhật | Model đã học và training history |
| 6. Evaluate | Chọn cấu hình trên validation, kiểm thử cuối | Đánh giá policy trên các episode riêng | Metrics và phân tích lỗi |
| 7. Inference và bàn giao | Áp dụng cho mẫu mới nếu có hỗ trợ | Dùng policy để chọn action | Ví dụ sử dụng và cách chạy lại |

## 06. Quản lý dữ liệu và ngăn rò rỉ (Data Leakage)

- Giữ nguyên dữ liệu gốc. Kiểm tra kích thước, kiểu dữ liệu, giá trị thiếu, trùng lặp, phân bố nhãn và các cột có thể tiết lộ đáp án.
- Chọn cách chia theo bối cảnh. Dùng stratification khi phù hợp với phân loại, chia theo nhóm khi nhiều mẫu thuộc cùng đối tượng, chia theo thời gian khi dự báo tương lai.
- Fit imputer, scaler, encoder, vectorizer, PCA và bộ chọn đặc trưng trên tập train của từng lần chia hoặc từng fold. Dùng lại các tham số đã học cho validation, test và inference.
- Chỉ áp dụng resampling và augmentation phục vụ huấn luyện trên train. Kiểm tra cùng một mẫu gốc có xuất hiện ở nhiều tập hay không.
- Với time series, xác định thời điểm dự báo và horizon. Mọi lag, rolling feature và biến ngoại sinh phải có sẵn tại thời điểm đưa ra dự báo. Kiểm tra căn chỉnh timestamp giữa dự báo và giá trị thật.

## 07. Thiết kế Class và Build Model

- Dùng hàm cho phép biến đổi độc lập. Dùng class khi cần giữ trạng thái, quản lý tài nguyên hoặc thay thế nhiều cách triển khai qua cùng giao diện.
- Trước khi viết class, xác định trách nhiệm, thuộc tính, phương thức, phụ thuộc, đầu vào và đầu ra. Ưu tiên kết hợp các đối tượng có trách nhiệm riêng.
- Dùng `__init__()` để nhận cấu hình và phụ thuộc. Tách `build()` khi có lợi cho việc khởi tạo nhiều cấu hình. Giữ quy ước sẵn có của framework nếu framework đã hỗ trợ khởi tạo trực tiếp.
- Khi build, suy ra số đặc trưng, số lớp hoặc kích thước không gian hành động từ dữ liệu và đặc tả đã kiểm tra. Tránh gán cứng kích thước chỉ đúng với một bộ dữ liệu.
- Tách khởi tạo khỏi huấn luyện, đánh giá và ghi file. Không vô tình khởi tạo lại trọng số hoặc Q-table khi chuyển từ train sang evaluate.

## 08. Áp dụng quy tắc riêng cho Machine Learning

- Khi cần đánh giá hiệu quả, chọn baseline dễ giải thích và phù hợp với bài toán. So sánh các mô hình trên cùng cách chia dữ liệu, cùng target và cùng metric.
- Nếu dùng scikit-learn, ưu tiên ghép preprocessing và estimator trong Pipeline để cross-validation fit lại đúng từng fold.
- Với phân loại mất cân bằng, xem precision, recall, F1 và confusion matrix theo lớp. Nêu lớp dương và cách tính trung bình. Chọn ngưỡng trên validation nếu cần.
- Với hồi quy và dự báo, báo cáo MAE hoặc RMSE trên đơn vị gốc. Tránh diễn giải MAPE khi giá trị thật bằng hoặc gần 0.
- Với clustering, mô tả đặc trưng, chuẩn hóa, khoảng cách, số cụm và noise nếu có. Kiểm tra điều kiện tính silhouette. Không ép bài toán không giám sát phải có nhãn hoặc phương thức predict cho mẫu mới.

## 09. Áp dụng quy tắc riêng cho Deep Learning

- Kiểm tra một batch trước khi train dài. Đối chiếu shape, dtype, device, miền giá trị, định dạng nhãn, đầu ra của mạng và loss.
- Ví dụ, khi dùng PyTorch CrossEntropyLoss với nhãn chỉ số cho phân loại một nhãn, truyền logits [B, K] và nhãn kiểu `torch.long` có shape [B]. Tránh áp dụng softmax trước loss này.
- Kiểm tra một bước cập nhật có gradient và loss hữu hạn. Nếu model không học, thử fit một tập rất nhỏ để tìm lỗi dữ liệu hoặc training loop.
- Tách chế độ train và evaluation. Với PyTorch, dùng `model.eval()` cùng `torch.no_grad()` hoặc `torch.inference_mode()` khi đánh giá thông thường. Chuyển về `model.train()` khi tiếp tục học.
- Theo dõi train và validation theo epoch. Nếu chọn checkpoint tốt nhất, ghi rõ metric, chiều tối ưu và epoch. Nạp đúng checkpoint đã chọn trước khi test.

## 10. Áp dụng quy tắc riêng cho Reinforcement Learning

- Mô tả observation, action, reward, trạng thái khởi đầu, điều kiện kết thúc và giới hạn bước. Phân biệt observation nhận được với trạng thái đầy đủ nếu môi trường chỉ quan sát được một phần.
- Tách vai trò. Environment phản hồi hành động, Agent chọn hành động và học, Trainer điều phối các episode, Evaluator đo hiệu quả của policy.
- Với Gymnasium, ghép dữ liệu thành `(obs, action, reward, next_obs, terminated, truncated)` trước khi gán `obs = next_obs`. Kết thúc episode khi một trong hai cờ bật.
- Khi tính TD target, chặn bootstrap ở trạng thái terminal thực sự. Nếu chỉ hết giới hạn thời gian bên ngoài bài toán, dùng observation cuối để bootstrap khi phù hợp với thuật toán.
- Chọn cách dùng kinh nghiệm theo thuật toán. Q-Learning có thể cập nhật ngay, DQN thường dùng replay buffer, PPO thu thập rollout. Với Offline RL, kiểm tra tập transition có sẵn và giới hạn của cách đánh giá.
- Khi đánh giá, dừng cập nhật tham số, dùng episode và seed riêng, ghi rõ chính sách chọn action. Báo cáo return trung bình, độ biến động, số episode và success rate nếu đã định nghĩa thành công.

## 11. Tổ chức thực nghiệm và tái lập kết quả

- Tập trung cấu hình vào một cell, một đối tượng hoặc một file phù hợp quy mô. Ghi lại nguồn và phiên bản dữ liệu hoặc môi trường, seed, hyperparameters, thư viện và lệnh chạy.
- Đặt seed cho các nguồn ngẫu nhiên thực sự dùng. Nêu giới hạn tái lập nếu thiết bị hoặc phép toán còn yếu tố bất định.
- Chạy thử quy mô nhỏ trước tác vụ tốn tài nguyên. Phân biệt kết quả chạy thử với thực nghiệm đầy đủ. Khi so sánh, ghi rõ ngân sách huấn luyện và các yếu tố đã thay đổi.
- Dùng validation hoặc cross-validation để chọn cấu hình. Giữ test cho đánh giá cuối. Nếu đã dùng test để điều chỉnh, công khai hạn chế đó.

## 12. Đánh giá, trực quan hóa và inference

- Mỗi bảng kết quả cần ghi rõ mô hình, dữ liệu đánh giá, metric, đơn vị và chiều tốt hơn. Chỉ kết luận mô hình tốt hơn trong điều kiện đã đo.
- Chọn biểu đồ trả lời câu hỏi của đề. Ghi tên trục, đơn vị, chú giải và cửa sổ làm mượt nếu có. Phân biệt learning curve lúc train với hiệu suất đánh giá độc lập.
- Viết nhận xét theo trình tự **số liệu → so sánh → giải thích có căn cứ → hạn chế**. Phân biệt nguyên nhân đã kiểm chứng với giả thuyết.
- Nếu cần tái sử dụng model, lưu kèm preprocessing, thứ tự đặc trưng, ánh xạ nhãn hoặc action và cấu hình cần thiết. Nạp lại và thử một đầu vào hợp lệ từ đầu đến cuối.

## 13. Tổ chức thư mục, notebook và phong cách code

| Quy mô | Cách tổ chức ưu tiên |
| --- | --- |
| Lab nộp một notebook | Chia mục theo câu hỏi của đề. Đặt cấu hình ở đầu, kết quả và nhận xét ngay sau phần thực nghiệm. |
| Project nhiều lần thực nghiệm | Tách code dùng lại vào src/, cấu hình vào configs/, notebook phân tích vào notebooks/, kết quả vào outputs/ và kiểm thử vào tests/ khi cần. |
| Project có sẵn | Giữ cấu trúc và cách chạy hiện tại. Bổ sung đúng phần thiếu, tránh tạo thư mục trống hoặc viết lại toàn bộ. |

- Dùng đường dẫn tương đối hoặc cấu hình với `pathlib.Path`. Nêu thư mục chạy lệnh. Tránh phụ thuộc đường dẫn riêng của máy cá nhân.
- Tránh ghi đè dữ liệu gốc và kết quả quan trọng của lần chạy trước. Không lưu mật khẩu, token hoặc khóa API trong code, notebook hay log.

### Coding & Comment Guidelines

- Sử dụng tiếng Anh khi đặt tên biến, hàm và class.
- Sử dụng `snake_case` cho tên biến và hàm.
- Sử dụng `PascalCase` cho tên class.
- Comment bằng tiếng Việt tự nhiên, ngắn gọn, dễ hiểu.
- Giữ nguyên các thuật ngữ chuyên ngành tiếng Anh.
- Ưu tiên giải thích mục đích và lý do xử lý.
- Không comment dư thừa hoặc diễn giải từng dòng code.
- Sử dụng docstring cho các hàm và class quan trọng.
- Ghi chú tensor shape tại các bước xử lý cần thiết.
- Sử dụng Markdown cell để trình bày lý thuyết, mục tiêu và nhận xét kết quả trong Jupyter Notebook bằng tiếng Việt.
- Loại bỏ code thừa và các comment không còn phù hợp.

## 14. Kiểm thử và bàn giao

Trước khi kết thúc, kiểm tra các mục áp dụng cho yêu cầu hiện tại.

- [ ] Mỗi yêu cầu của đề có vị trí thực hiện và bằng chứng tương ứng trong file, cell, bảng hoặc biểu đồ.
- [ ] Đầu ra của từng bước khớp đầu vào bước sau. Đã kiểm tra ít nhất một mẫu, batch hoặc transition qua các thành phần đã thay đổi.
- [ ] Đã kiểm tra cách chia dữ liệu, nguy cơ rò rỉ và sự tách biệt giữa training và evaluation.
- [ ] Đã chạy các test liên quan. Với notebook, khởi động lại kernel và chạy từ đầu đến cuối khi có đủ dữ liệu và tài nguyên.
- [ ] Các số liệu và nhận xét khớp với output thực tế. Không tạo số liệu giả hoặc báo đã chạy khi chưa chạy.
- [ ] Người học có thể chạy lại từ hướng dẫn, hiểu quyết định chính và xác định phần còn hạn chế.

Khi bàn giao, nêu ngắn gọn **đã làm gì, chạy thế nào, đã kiểm tra gì, kết quả thực tế và phần chưa xác minh**. Nếu bị chặn, chỉ rõ nguyên nhân, phần đã kiểm tra được và bước cụ thể để hoàn tất.
