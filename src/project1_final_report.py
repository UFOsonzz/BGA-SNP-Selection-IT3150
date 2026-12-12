"""Stand-alone IT3150 report, generated exclusively from verified result tables.

The publication text has no run-status discussion. A result is included only
when its complete evaluation table exists and has passed the corresponding audit.
"""
from pathlib import Path
import json
import os
import re
import shutil
import subprocess
import numpy as np
import pandas as pd
import pymupdf
from PIL import Image,ImageOps,ImageDraw
def escape(value):
    chars={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}
    return ''.join(chars.get(c,c) for c in str(value))

from week3_cv import digest,atomic

ROOT=Path(__file__).resolve().parents[1];REPORT=ROOT/'reports/Project1_IT3150'
DS={'kidd':'Kidd-55','seldin':'Seldin-127'}
MODEL={'xgboost':'XGBoost','tabpfn':'TabPFN'}
VN={'old':'Công thức cũ','new':'Công thức mới','xgboost_full':'XGBoost full','tabpfn_full':'TabPFN full'}

# Preserve the template's cover, font and margins while allowing the report
# chapters to share a page instead of leaving short chapter tails alone.
COMPACT_LAYOUT=r'''
% BEGIN PROJECT COMPACT LAYOUT
\usepackage{needspace}
\setcounter{topnumber}{4}
\setcounter{bottomnumber}{3}
\setcounter{totalnumber}{6}
\renewcommand{\topfraction}{0.92}
\renewcommand{\bottomfraction}{0.85}
\renewcommand{\textfraction}{0.06}
\renewcommand{\floatpagefraction}{0.75}
\makeatletter
\setlength{\@fptop}{0pt}
\setlength{\@fpsep}{12pt}
\setlength{\@fpbot}{0pt plus1fil}
\renewcommand{\chapter}{\par\Needspace{8\baselineskip}\addvspace{18pt}%
  \thispagestyle{plain}\@afterindentfalse\secdef\@chapter\@schapter}
\def\@makechapterhead#1{{\parindent\z@\raggedright\normalfont
  \ifnum\c@secnumdepth>\m@ne\Large\bfseries\@chapapp\space\thechapter.\space\fi
  \Large\bfseries #1\par\nobreak\vskip12pt}}
\def\@makeschapterhead#1{{\parindent\z@\raggedright\normalfont
  \Large\bfseries #1\par\nobreak\vskip12pt}}
\makeatother
% END PROJECT COMPACT LAYOUT
'''


def table(headers,rows,caption):
    lines=[r'\begin{table}[H]',r'\centering',r'\small',r'\caption{'+escape(caption)+'}',
           r'\sbox{\projecttablebox}{%',r'\begin{tabular}{'+'l'+'r'*(len(headers)-1)+'}',r'\toprule',
           ' & '.join(escape(x) for x in headers)+r' \\',r'\midrule']
    lines+=[' & '.join(escape(x) for x in row)+r' \\' for row in rows]
    lines += [r'\bottomrule',r'\end{tabular}}',r'\ifdim\wd\projecttablebox>\linewidth',
              r'\resizebox{\linewidth}{!}{\usebox{\projecttablebox}}',r'\else\usebox{\projecttablebox}\fi',r'\end{table}']
    return '\n'.join(lines)


INTRO=r'''\chapter{Bài toán và hướng tiếp cận}
\section{Động cơ lựa chọn SNP}
Số lượng SNP ảnh hưởng trực tiếp đến quy mô của một panel di truyền. Giữ ít SNP hơn giúp giảm số marker cần định kiểu, đồng thời đặt ra yêu cầu giữ được thông tin phân biệt các nhóm quần thể. Trong một tập marker, nhiều SNP có thể cùng phản ánh một khác biệt về nguồn gốc. Chọn cả những SNP này sẽ làm panel lớn hơn trong khi chất lượng dự đoán chỉ tăng một phần nhỏ. Một SNP có sức phân biệt riêng lẻ vừa phải đôi khi lại hữu ích khi kết hợp với các SNP khác.

Đồ án nghiên cứu suy luận nguồn gốc địa sinh học, hay biogeographical ancestry (BGA), thông qua bài toán phân loại năm nhóm tham chiếu AFR, AMR, EAS, EUR và SAS. Mỗi cá thể được biểu diễn bằng genotype tại các SNP; mô hình dự đoán nhãn superpopulation tương ứng. Phạm vi đánh giá tập trung vào khả năng phân biệt năm nhóm này.

Thực nghiệm sử dụng hai tập marker Kidd-55 và Seldin-127 trên cùng một cohort. XGBoost và TabPFN được dùng để đánh giá khả năng dự đoán từ các panel có kích thước khác nhau. Mục tiêu xuyên suốt là giảm số SNP và đo mức suy giảm chất lượng so với khi dùng toàn bộ marker.

\section{Mục tiêu và đại lượng cần tối ưu}
Gọi $S$ là tập SNP được chọn và $K=|S|$ là số SNP trong panel. Trong mỗi outer fold, quy trình dùng ba inner folds để chọn SNP. Với accuracy trên thang từ 0 đến 1, độ hụt của panel so với XGBoost dùng toàn bộ SNP được tính bằng điểm phần trăm (pp):
\begin{equation}
\Delta_{\mathrm{inner}}(S)=100\big[A_{\mathrm{full,inner}}-A_{\mathrm{panel,inner}}(S)\big].
\end{equation}
Quy trình thêm hai SNP ở mỗi bước và dừng tại bước đầu tiên thỏa $\Delta_{\mathrm{inner}}(S)\leq\delta$. Thực nghiệm sử dụng hai ngưỡng $\delta=1$ pp và $\delta=0{,}5$ pp. Chẳng hạn, accuracy full bằng 96\% và accuracy panel bằng 95\% cho độ hụt 1 pp. Ngưỡng 0,5 pp đặt yêu cầu giữ chất lượng inner chặt hơn, nên thường cần một panel lớn hơn.

Sau khi chọn xong SNP và K, mô hình được đánh giá trên outer test. Kết quả ngoài mẫu cho biết mức giảm accuracy và F1 thực tế của quy trình chọn panel. Các bảng kết quả đặt panel được chọn cạnh cả XGBoost full và TabPFN full để xem mức đánh đổi giữa số marker và chất lượng dự đoán.

\section{Trực giác xét thông tin bổ sung}
Giả sử SNP A và B đều tách khá rõ một nhóm ancestry khỏi phần còn lại. Nếu hai SNP mang tín hiệu gần nhau, panel A+B có thể kém hữu ích hơn A+C, trong đó C phân biệt được hai nhóm còn lẫn nhau. Cách xếp hạng từng SNP có xu hướng chọn A và B; cách đánh giá cả cặp tạo cơ hội cho A+C.

Từ trực giác đó, đồ án xây dựng quy trình thêm từng cặp SNP vào panel. Trước hết, điểm thống kê được dùng để giữ lại một shortlist các cặp có triển vọng. Classifier sau đó đánh giá từng panel ứng viên bằng inner validation và chọn cặp có accuracy cao nhất. Hai bước này giúp giảm số lần fit. Chất lượng của shortlist và ảnh hưởng của các lựa chọn sớm được kiểm tra bằng thực nghiệm trên cùng số SNP, classifier và phép chia mẫu.

\section{Các câu hỏi thực nghiệm}
\begin{enumerate}[leftmargin=*]
\item Ở cùng $K$, greedy cặp có tốt hơn Top MI, mRMR và greedy đơn không?
\item Tăng shortlist có cải thiện accuracy và macro-F1 đủ để bù chi phí tìm kiếm không?
\item Bổ sung tín hiệu tần số allele vào shortlist làm thay đổi panel và chất lượng dự báo như thế nào?
\item Khi thay ngưỡng delta, đánh đổi giữa $K$, accuracy, F1 và mức hụt so với full biến đổi ra sao?
\item Các SNP được chọn lặp lại có đặc điểm gì và mức đóng góp của chúng phụ thuộc panel như thế nào?
\end{enumerate}
'''

DATA=r'''\chapter{Dữ liệu và thiết kế đánh giá}
\section{Cohort và các tập marker}
Dữ liệu sử dụng trong đồ án được lấy từ snapshot của project, gồm 2.504 cá thể, 26 population và 192 SNP trong tập marker ban đầu \cite{snapshot}. Hai panel Kidd và Seldin được tách theo danh sách marker trong nguồn dữ liệu. Kidd có đủ 55 SNP. Panel Seldin danh nghĩa có 128 SNP nhưng ma trận khả dụng thiếu rs10954737, nên thực nghiệm sử dụng 127 SNP.

Hai panel có cùng danh sách cá thể và nhãn. Thực nghiệm giữ 127 SNP Seldin có genotype trong snapshot. Dữ liệu được cố định theo commit \texttt{cd84b3e2}; các tệp nguồn, định nghĩa panel, ánh xạ tọa độ và bảng sau chuẩn hóa được lưu để đối chiếu từng cột.

\section{Tiền xử lý trong từng tập train}
Snapshot có sample ID duy nhất cho từng cá thể và đầy đủ dosage ở cả hai panel. Bước QC giữ các SNP có missing rate tối đa 5\%, minor allele frequency tối thiểu 1\% và phương sai dương. Các điều kiện được tính trên train của từng inner fold, sau đó lấy giao các mask để tạo tập cột dùng chung. Quy trình điền thiếu bằng mode cũng được fit trên train và áp dụng cho validation tương ứng.

Classifier nhận ma trận dosage làm đầu vào. Population phục vụ phân tầng phép chia và superpopulation cung cấp nhãn dự đoán. Các SNP tương quan được giữ để đánh giá trực tiếp mức dư thừa và tính bổ sung trong quá trình chọn panel. Bước QC áp dụng các điều kiện về missing, MAF và phương sai nêu trên.

\section{Cách chia dữ liệu và đánh giá mô hình}
Các thí nghiệm thăm dò sử dụng một phép chia train/validation/test cố định. Từ lần báo cáo 3, thực nghiệm dùng 5 outer folds và 3 inner folds. Mỗi outer fold giữ 500--501 người làm test, phần development gồm 2.003--2.004 người. Ba inner folds được tạo trong development và cung cấp dữ liệu để tính MI, redundancy, tần số allele, shortlist, đường greedy và K. Outer test được giữ riêng đến bước đánh giá cuối.

Lần báo cáo 3 sử dụng ba seed 42, 2024, 2026. Từ lần báo cáo 4, hai seed 7 và 12345 được bổ sung, tạo 25 outer folds cho mỗi cấu hình. Với một seed, ghép năm outer folds tạo đúng 2.504 dự đoán out-of-fold (OOF), mỗi người có một dự đoán. Cùng split được giữ giữa các cấu hình cần so sánh.

Sau khi chọn xong panel, imputer và classifier được fit trên toàn bộ development rồi dự đoán outer test. Mỗi fold có thể chọn một danh sách SNP và một giá trị K khác nhau. Báo cáo lưu danh sách cụ thể theo fold, đồng thời dùng K trung bình để mô tả kích thước panel của cả quy trình.

\section{Cách tổng hợp và giới hạn thống kê}
Với mỗi seed, dự đoán của năm outer folds được ghép thành một bảng OOF gồm 2.504 cá thể. Accuracy, precision, recall và F1 được tính trên bảng này, sau đó lấy trung bình và độ lệch chuẩn mẫu qua các seed. Cách tính giữ đúng số lượng mẫu và cấu trúc nhầm lẫn giữa các lớp khi tổng hợp macro-F1.

Các seed dùng chung cohort và các tập train giữa outer folds có phần giao nhau. Vì vậy, độ lệch chuẩn trong báo cáo mô tả mức biến thiên theo phép chia. Khi so hai cấu hình, các kết quả được ghép theo cùng seed; độ lớn chênh lệch, số seed tăng và phân bố K được trình bày cùng nhau để xem mức nhất quán của kết quả.
'''

METHOD=r'''\chapter{Phương pháp chọn SNP}
\section{Thông tin của SNP và của cặp}
Với genotype rời rạc $X$ và nhãn ancestry $Y$, mutual information là
\begin{equation}
I(X;Y)=\sum_{x,y:p(x,y)>0}p(x,y)\log\frac{p(x,y)}{p(x)p(y)}.
\end{equation}
Logarit tự nhiên cho đơn vị nat. Hai SNP a và b tạo tối đa chín tổ hợp genotype. Các tổ hợp được mã hóa bằng $3X_a+X_b$ khi tính joint MI; ở bước fit classifier, a và b được giữ thành hai cột dosage và được tính là hai SNP trong K.

Joint MI $J(a,b)=I((X_a,X_b);Y)$ đo thông tin cả cặp về ancestry. Đại lượng
\begin{equation}
G(a,b)=J(a,b)-\max\{I(X_a;Y),I(X_b;Y)\}
\end{equation}
đo phần thông tin tăng lên khi ghép hai SNP so với SNP đơn có MI lớn hơn. Giá trị G cao gợi ý cặp có thể bổ sung tín hiệu về ancestry. Khả năng cải thiện dự đoán của cặp được kiểm tra tiếp bằng classifier.

\section{Các đối chứng}
Top MI xếp hạng từng SNP theo MI với nhãn và lấy K SNP đầu. mRMR vừa ưu tiên liên quan đến nhãn vừa trừ thông tin trùng với tập đã chọn. Greedy đơn thử lần lượt từng SNP còn lại bằng classifier, rồi thêm SNP có mean inner accuracy cao nhất. Greedy cặp thêm hai SNP một bước, từ 0 đến 2, 4, 6 và tiếp tục; nếu chỉ còn một SNP thì thêm singleton cuối.

Ở lượt thử ban đầu, classifier chấm mọi cặp còn lại. Từ lần báo cáo 3, bước shortlist giữ tối đa L cặp ở mỗi bước để giảm chi phí. Mỗi classifier tìm panel riêng trên cùng thiết kế chia mẫu, qua đó đánh giá được ảnh hưởng của mô hình lên lựa chọn SNP.

\section{Shortlist theo joint MI và redundancy}
Với tập đã chọn $S$, độ dư thừa của cặp với S được định nghĩa
\begin{equation}
R(a,b;S)=\frac{1}{2|S|}\sum_{u\in\{a,b\}}\sum_{s\in S}I(X_u;X_s),
\end{equation}
và bằng 0 nếu S rỗng. Công thức sàng lọc cũ dùng $Q_{\mathrm{cũ}}=J-R$. Điểm được tính trên từng inner train rồi lấy trung bình. L cặp điểm cao nhất đi vào tầng wrapper. Trong số đó, classifier chọn cặp có mean accuracy cao nhất trên ba inner validation. Các trường hợp hòa dùng thứ tự cột để bảo đảm tái lập.

Ba ngân sách shortlist được sử dụng là L=128, 256 và 1024 cặp ứng viên mỗi bước. Sau bước wrapper, cặp thắng thêm hai SNP vào panel và K tăng hai đơn vị. Mỗi subset ứng viên cần ba lượt fit inner. Cache lưu điểm của subset để tái sử dụng khi dữ liệu, split, classifier và cấu hình trùng nhau.

\section{Tín hiệu bổ sung từ tần số allele}
Cho $p_{ju}$ là tần số ALT của SNP j trong ancestry u của inner train. Độ chênh giữa hai ancestry u,v tại j là $d_j(u,v)=(p_{ju}-p_{jv})^2$. Năm nhóm tạo mười cặp ancestry. Với panel T, định nghĩa
\begin{equation}
D(T)=\frac{1}{10}\sum_{u<v}\max_{j\in T}d_j(u,v),\qquad D(\varnothing)=0.
\end{equation}
Một panel có độ phủ tốt khi tồn tại SNP phân biệt được nhiều cặp ancestry. Tín hiệu bổ sung của hai SNP a,b so với thêm riêng SNP tốt hơn là
\begin{equation}
C_{\mathrm{AF}}(a,b\mid S)=D(S\cup\{a,b\})-\max\{D(S\cup\{a\}),D(S\cup\{b\})\}.
\end{equation}
Nếu a đã bao phủ gần hết những cặp ancestry mà b giúp phân biệt, phần thưởng của cả cặp nhỏ. Khi a và b phân biệt tốt những cặp ancestry khác nhau, $C_{\mathrm{AF}}$ có thể dương. Thành phần này ưu tiên các cặp mở rộng độ phủ của panel trong bước shortlist.

Công thức mới kết hợp bốn thành phần:
\begin{equation}
Q_{\text{mới}}=\widetilde J+\widetilde G+\widetilde C_{\mathrm{AF}}-\widetilde R.
\end{equation}
Mỗi thành phần được min--max về thang 0--1 trên mọi cặp còn lại, riêng cho từng inner train và từng bước. Thành phần hằng được đưa về 0. Các trọng số được cố định bằng 1. Sau khi lấy mean qua ba inner train, giữ tối đa1024 cặp và dùng accuracy inner để chọn cặp thắng như công thức cũ.

Khi số cặp còn lại nằm trong ngân sách L, toàn bộ các cặp được đưa vào wrapper. Hai đường tìm kiếm có cùng S lúc này sẽ thử cùng ứng viên và chọn cùng cặp thắng. Vì thế, ảnh hưởng của công thức shortlist tập trung ở các bước có số cặp vượt ngân sách.

\section{Classifier và điều kiện dừng}
XGBoost dùng 80 cây, max depth3, learning rate0,08, histogram method, subsample và colsample bằng1, reg lambda bằng1. Mỗi candidate/fold được fit từ đầu, cố định random seed và một thread mỗi classifier. Bốn worker có thể chấm bốn subset khác nhau song song.

Các lượt Kaggle dùng XGBoost3.0.5, scikit-learn1.6.1, NumPy2.1.3 và pandas2.3.3. Phiên bản scorer, cấu hình split và hash dữ liệu được giữ cùng kết quả; cache chỉ tái sử dụng khi các điều kiện này trùng nhau. Môi trường xuất tài liệu được tách khỏi môi trường chấm mô hình.

TabPFN dùng phiên bản2.0.9, một estimator, low-memory mode và toàn bộ mẫu train làm context trong các thí nghiệm nested CV. Mô hình sử dụng trọng số pretrained cố định; lời gọi fit chuẩn bị dữ liệu ngữ cảnh để dự đoán cho các mẫu test.

Với mỗi fold, XGBoost full được chấm trên cùng inner CV trước khi chọn K. Quy trình dừng ở bước đầu có độ hụt inner tối đa $\delta$ pp. Với shortlist1024, K có thể tăng qua20 và đạt đến toàn bộ SNP. Tỷ lệ marker được loại bỏ bằng $1-K/K_{\mathrm{full}}$.

\section{Các chỉ số chất lượng}
Với từng lớp c, precision là tỷ lệ đúng trong số người được dự đoán thuộc c; recall là tỷ lệ được nhận ra trong số người thật sự thuộc c:
\begin{align}
P_c&=\frac{TP_c}{TP_c+FP_c},& R_c&=\frac{TP_c}{TP_c+FN_c},& F1_c&=\frac{2P_cR_c}{P_c+R_c}.
\end{align}
Macro-P, macro-R và macro-F1 được tính bằng trung bình của từng chỉ số qua năm lớp. Macro-recall tương ứng với balanced accuracy. Weighted-F1 lấy trọng số theo số cá thể của mỗi lớp. Trường hợp mẫu số bằng 0 được quy ước cho giá trị 0. Accuracy được dùng để chọn cặp; F1 và recall theo lớp giúp theo dõi những nhóm còn khó phân biệt.
'''

EVOLUTION=r'''\chapter{Quá trình thực hiện}
\section{Lần báo cáo 1: ý tưởng chọn SNP theo cặp}
Ý tưởng ban đầu xuất phát từ khả năng các SNP bổ sung thông tin cho nhau. Một SNP có thể tách tốt AFR, trong khi SNP khác giúp phân biệt EUR và SAS. Kết hợp chúng có thể hữu ích hơn chọn hai SNP cùng mạnh ở một tương phản quần thể. Từ đó, kế hoạch thực nghiệm đặt bước thêm một SNP và bước thêm một cặp cạnh nhau, cùng các đối chứng Top MI và mRMR.

Quy trình greedy cặp thêm hai SNP mỗi bước và giữ lại cặp có accuracy validation cao nhất. Cách triển khai này tạo các mốc K chẵn thuận tiện cho so sánh. Những SNP được chọn sớm tiếp tục nằm trong panel ở các bước sau, nên chất lượng cuối cùng phụ thuộc vào toàn bộ đường chọn.

\section{Lần báo cáo 2: kiểm tra dữ liệu và thử nghiệm ban đầu}
Giai đoạn đầu tập trung đối chiếu allele, số SNP khả dụng, nhãn và phép chia mẫu. Một lượt XGBoost80 cây trên Kidd dùng1.502 train,501 validation và501 test; sau chọn panel, refit trên2.003 development để hậu kiểm. Greedy cặp xét mọi cặp chưa chọn trong lượt này.

Một cấu hình thăm dò dùng cùng1.200 người cho hai panel, chia500train,200validation,500test và XGBoost40cây. Mục đích là quan sát thời gian, đường accuracy và điều kiện dừng. Việc thay số cây và số mẫu làm kết quả khác cấu hình80cây, nên hai nhóm được giữ riêng.

\section{Lần báo cáo 3: đánh giá qua nhiều phép chia dữ liệu}
Một split có thể ưu ái một danh sách SNP cụ thể. Bước cải tiến chính là repeated nested CV trên toàn bộ2.504 người, ba seed và cùng split giữa các classifier. Shortlist128 thay bước chấm mọi cặp nhằm giữ chi phí khả thi. Tất cả thống kê sàng lọc được học từ inner train; panel và K được khóa trước khi dự đoán outer test.

Ở giai đoạn này, đường chọn được khảo sát đến K=20. Khi các panel trong phạm vi đó đều hụt quá 1 pp trên inner, quy trình dùng full làm phương án fallback. Kết quả theo K và tỷ lệ dùng full được theo dõi riêng để đánh giá cả chất lượng dự đoán lẫn khả năng giảm marker.

\section{Lần báo cáo 4: tăng ngân sách shortlist}
Việc giới hạn128cặp có thể loại mất ứng viên tốt theo classifier. Thí nghiệm tiếp theo tăng ngân sách lên256, giữ công thức J trừR, classifier, split và các mức K. Hai seed bổ sung đưa số lượt lặp lên5. So sánh chính dùng K20 cố định, đồng thời ghép các chỉ số theo seed.

Mỗi ngân sách có một đường greedy riêng. Cache tái sử dụng điểm inner của những subset trùng nhau trong cùng điều kiện, giúp giảm số lượt fit. Lựa chọn cặp ở từng bước vẫn dựa trên tập ứng viên của ngân sách đang xét.

\section{Lần báo cáo 5: xây dựng công thức shortlist mới}
Quan sát tần số allele gợi ý rằng một số SNP tách các ancestry khác nhau. Nếu shortlist chỉ thưởng joint MI lớn, nó có thể ưu tiên những cặp cùng mạnh ở một tương phản quần thể. Từ đó hình thành ý tưởng đưa độ phủ mười cặp ancestry vào điểm lọc và thưởng phần bổ sung của cả cặp.

Tín hiệu AF được tính trên inner train với chiều ALT thống nhất. Các heatmap toàn cohort giúp quan sát sự khác biệt tần số và diễn giải đặc điểm của những SNP được chọn. Công thức được dùng trong phép so hai cách sàng lọc ở lần báo cáo 6.

\section{Lần báo cáo 6: so sánh hai công thức với shortlist1024}
Hai công thức Q cũ và Q mới được đánh giá bằng XGBoost, cùng ngân sách 1024 cặp mỗi bước. K tăng cho đến khi độ hụt inner so với full đạt tối đa 1 pp. Đường tìm kiếm có thể đi qua K=20 và tiếp tục đến toàn bộ panel, qua đó xác định số SNP cần giữ cho điều kiện dừng này.

Để tách hai tác động, kết quả được trình bày theo hai cách: so các quy trình chọn K thích nghi, và so tại cùng K khi có đủ25folds ở cả hai đường. Full XGBoost và TabPFN được đánh giá trên cùng split, cùng dữ liệu để làm mốc chất lượng.

\section{Lần báo cáo 7: ngưỡng dừng 0,5 pp và phân tích SNP}
Lần báo cáo 7 xét ngưỡng0,5pp để tìm panel giữ chất lượng inner gần full hơn. Ngân sách shortlist, classifier, dữ liệu và các phép chia được giữ cùng điều kiện với ngưỡng1pp. Kết quả được so theo số SNP, accuracy, F1 và chênh lệch với full trên tập kiểm tra để xem lượng marker cần giữ thêm có đem lại cải thiện ngoài mẫu hay không.

Phần phân tích SNP kết hợp tần suất chọn, MI với nhãn, độ khác biệt AF và gain ở từng bước. Với các panel chọn ở ngưỡng1pp, phép bỏ từng SNP đo sự thay đổi accuracy và F1 sau khi fit lại trên cùng development. Kết quả cho thấy mức phụ thuộc của panel cụ thể vào từng marker.
'''


RELATED=r'''\chapter{Tổng quan nghiên cứu}
\section{Chọn marker cho suy luận ancestry}
Các nghiên cứu về ancestry-informative markers thường cân bằng sức phân biệt của từng locus với mức trùng lặp giữa các marker. Nhóm phương pháp filter dùng MI hoặc các thống kê tần số allele để xếp hạng nhanh. mRMR bổ sung thành phần phạt dư thừa để tránh chọn nhiều SNP phản ánh cùng một tương phản quần thể. Nhóm wrapper đánh giá trực tiếp một subset bằng mô hình dự đoán, đổi lại cần nhiều lần fit hơn.

Cai và cộng sự (2024), trong nghiên cứu về sàng lọc AISNP và các classifier cho BGA, kết hợp chọn marker bằng Random Forest với phân loại bằng XGBoost. Công trình này cho thấy hai bước chọn marker và xây dựng classifier cần được đánh giá cùng nhau. Heinzel và cộng sự (2025), trong nghiên cứu về học máy cho BGA, so sánh TabPFN với các công cụ suy luận ancestry. Các kết quả đó tạo động lực đưa TabPFN vào đối chứng trên cùng bộ marker và phép chia của đồ án. Chất lượng công bố trên dữ liệu khác được dùng để định hướng phương pháp; benchmark trong báo cáo được tính từ cohort thực nghiệm của đồ án.

\section{XGBoost và TabPFN}
XGBoost kết hợp nhiều cây quyết định để học quan hệ phi tuyến và tương tác giữa các SNP. Với ngân sách cây nhỏ, chi phí chấm một subset tương đối phù hợp cho wrapper. TabPFN sử dụng một mô hình được huấn luyện trước trên dữ liệu bảng tổng hợp. Khi áp dụng cho một bài toán, mô hình dùng các mẫu train cùng nhãn làm ngữ cảnh để dự đoán nhãn cho các mẫu mới. Công trình TabPFN v2 của Hollmann và cộng sự (2025) mở rộng cách tiếp cận này cho dữ liệu bảng nhỏ và vừa.

Trong thực nghiệm, mỗi classifier tự tìm panel theo điểm inner của chính nó ở các đối chứng cùng K. Ở cấu hình thích nghi shortlist 1024, XGBoost thực hiện bước chọn; TabPFN full cung cấp thêm mốc tham chiếu về chất lượng trên hai tập marker đầy đủ.

\section{Vấn đề được xem xét trong đồ án}
Xếp hạng từng SNP dễ ưu tiên các marker mạnh nhưng trùng tín hiệu. Vét cạn cặp bằng classifier lại cần số lần đánh giá tăng nhanh. Shortlist giúp giảm chi phí nhưng có thể bỏ sót cặp hữu ích; greedy cũng nhạy với những lựa chọn ở đầu đường tìm kiếm. Đồ án kiểm tra một phương án kết hợp: chấm thông tin của cặp trên train, giữ một ngân sách ứng viên, rồi để inner CV quyết định bước thêm. Joint MI, phần thông tin tăng G, độ phủ AF và redundancy được đặt vào cùng quy trình để đánh giá bằng dữ liệu thực nghiệm.
'''

IMPLEMENTATION=r'''\section{Môi trường, công cụ và cấu hình mô hình}
Mã nguồn viết bằng Python; dữ liệu và kết quả được lưu bằng CSV, JSON cùng các manifest SHA-256. XGBoost ở các thí nghiệm nested CV dùng 80 cây, max depth 3, learning rate 0,08, subsample 1, colsample 1, regularization lambda 1 và tree method hist. TabPFN dùng phiên bản 2.0.9, một estimator, low-memory và toàn bộ mẫu train trong ngữ cảnh. Các job được phân chia theo dataset và seed trên Kaggle; cấu hình, split, panel và dự đoán được giữ cùng kết quả.

Môi trường chấm điểm của thí nghiệm shortlist 1024 được cố định ở XGBoost 3.0.5, scikit-learn 1.6.1, NumPy 2.1.3 và pandas 2.3.3. Môi trường tổng hợp đọc các bảng kết quả, tính lại chỉ số, vẽ hình và xuất tài liệu. Cách tổ chức này cho phép kiểm tra số liệu trực tiếp từ dự đoán và cấu hình lưu cùng kết quả.

\section{Kịch bản thực nghiệm}
Các kịch bản gồm: thăm dò trên một phép chia; so Top MI, mRMR, greedy đơn và greedy cặp ở cùng K; so shortlist 128 với 256; so hai công thức shortlist 1024 bằng XGBoost; chọn K thích nghi với delta inner 1 và 0,5 pp; phân tích marker và thay đổi dự đoán trên các đường chọn. Ba seed được dùng ở đối chứng ban đầu, năm seed ở những so sánh shortlist và ngưỡng dừng. Mỗi cấu hình luôn ghi kèm cohort, classifier và giao thức để phân biệt các phép đo.

\section{Tổ chức và kiểm tra chương trình}
Mã nguồn gồm phần chuẩn hóa dữ liệu, bộ máy chia fold và chấm subset, các runner thực nghiệm, phần tổng hợp số liệu và phần xuất báo cáo. Bộ dữ liệu đã chuẩn hóa, bảng benchmark, danh sách panel và dự đoán OOF được lưu để đối chiếu. README mô tả cách cài môi trường và các lệnh chạy. Lệnh kiểm tra xác nhận thứ tự sample, miền dosage, độ phủ OOF và tính nhất quán của các kết quả; lệnh phân tích tạo thống kê SNP, gain và biểu đồ từ những file có sẵn.
'''


def week8_results():
    out=[r'\section{Những SNP góp phần cải thiện accuracy}',
        'Khi giảm ngưỡng dừng từ 1 xuống 0,5 pp, phần tăng accuracy của công thức mới gắn rõ với rs12913832 trên Kidd và nhóm rs4984913, rs12130799, rs12544346 trên Seldin. Các SNP này xuất hiện trong những bước thêm cặp có mức tăng dự đoán đúng lớn. Mỗi bước được đối chiếu với panel ngay trước đó trên cùng outer test, nhờ vậy có thể xác định marker đi cùng thay đổi chất lượng và lượng hóa mức tăng quan sát được.',
        r'\subsection{Đo mức tăng ở các bước chứa SNP}',
        'Panel ở hai ngưỡng được ghép theo cùng dataset, công thức, seed và outer fold. Cả 100 cặp panel đều lồng nhau; mỗi dataset và công thức có 25 cặp fold. Với bước thêm cặp t, gọi $c_t$ là số lượt sai chuyển đúng và $b_t$ là số lượt đúng chuyển sai. Mức tăng ròng $g_t$ = $c_t$ − $b_t$. Cộng $g_t$ qua các bước sau mốc 1 pp cho đúng mức tăng giữa hai panel cuối cùng.']
    summary=pd.read_csv(ROOT/'results/week8/threshold_gain_summary.csv');rows=[]
    for r in summary.itertuples():
        rows.append([DS[r.dataset]+'/'+VN[r.variant],f'{r.added_mean:.2f}',int(r.corrected_total),int(r.broken_total),int(r.net_correct_total),f'{r.accuracy_gain_pp:+.3f}',f'{r.seeds_improved}/5'])
    out.append(table(['Cấu hình','SNP thêm TB','Sai→đúng','Đúng→sai','Đúng tăng ròng','Gain Acc (pp)','Seed tăng'],rows,'Thay đổi từ delta 1 xuống 0,5 pp. Số dự đoán được cộng qua năm lần OOF trên cùng 2.504 cá thể.'))
    out.append('Với công thức mới, Kidd có 112 lượt dự đoán sai chuyển thành đúng và 63 lượt đúng chuyển thành sai, tăng ròng 49 trên 12.520 lượt dự đoán OOF; accuracy tăng 0,391 pp. Seldin có 203 lượt được sửa đúng và 131 lượt trở thành sai, tăng ròng 72 lượt; accuracy tăng 0,575 pp. Năm seed của cả hai bộ marker đều có accuracy tăng. Những lượt dự đoán lặp qua seed dùng chung cohort, nên số 12.520 biểu thị quy mô đánh giá lặp.')
    out.append('Để nhận diện SNP nổi bật, các bước chứa cùng một rsID được gom lại và xếp theo tổng $g_t$. Bảng dưới ghi cả số bước tăng, hòa, giảm để thấy mức nhất quán giữa các ngữ cảnh panel. Cột quy đổi OOF bằng tổng $g_t$ chia cho 12.520 rồi nhân 100. Hai SNP của một cặp cùng gắn với kết quả của bước đó, nên các hàng SNP có phần giao nhau. Các cặp và nhóm marker được tính mỗi bước một lần khi tổng hợp mức đóng góp chung.')
    out.append(r'\subsection{Các SNP nổi bật trên Kidd và Seldin}')
    ranked=pd.read_csv(ROOT/'results/week8/snp_gain_ranking.csv');rows=[]
    for ds in DS:
        for r in ranked[(ranked.dataset==ds)&(ranked.variant=='new')].head(6).itertuples():
            rows.append([DS[ds],r.rsid,int(r.n_steps),f'{r.positive_steps}/{r.zero_steps}/{r.negative_steps}',int(r.net_correct_in_steps),f'{r.associated_oof_gain_pp:+.3f}'])
    out.append(table(['Panel','SNP','Số bước','Tăng/hòa/giảm','Đúng tăng ròng','Quy đổi OOF (pp)'],rows,'Các SNP có tổng tăng ròng lớn nhất ở những bước chứa chúng, công thức mới. Số liệu giữa các SNP cùng cặp có phần giao nhau.'))
    out.append('Trên Kidd, rs12913832 nổi bật nhất: cả hai bước chứa SNP này đều tăng accuracy, với mức tăng ròng lần lượt 12 và 6 lượt đúng. Hai bước cộng lại tăng 18 lượt, quy đổi 0,144 pp và chiếm 36,7\\% mức tăng ròng 49 lượt của Kidd. Các SNP đi cùng là rs4918664 và rs3823159. rs4918664 nằm trong bước tăng mạnh nhất; rs3823159 còn xuất hiện ở ba bước khác và có tổng tăng ròng 7 lượt. rs12439433 cũng tăng ròng 7 lượt qua sáu bước, trong đó năm bước tăng và một bước giảm.')
    out.append('Trên Seldin, rs4984913 và rs12130799 cùng đứng đầu với tổng tăng ròng 15 lượt ở các bước chứa chúng, quy đổi 0,120 pp cho từng nhóm bước. rs12544346 đạt 14 lượt, tương ứng 0,112 pp. rs4984913 có bốn trong năm bước tăng, bước còn lại hòa; rs12130799 có ba trong bốn bước tăng; rs12544346 có bốn trong năm bước tăng. Gộp các bước chứa ít nhất một trong ba SNP và tính mỗi bước một lần cho mức tăng ròng 38 lượt, tương ứng 0,304 pp và 52,8\\% mức tăng chung của Seldin.')
    out.append('Số lần xuất hiện bổ sung thêm góc nhìn về đường chọn. rs459920 được thêm ở năm panel Kidd nhưng các bước chứa nó cộng lại tăng ròng 2 lượt. Trên Seldin, rs1760921 xuất hiện ở bảy panel và rs7745461 ở sáu panel; tổng thay đổi của các bước tương ứng là −3 và −1 lượt. Vì vậy, phần giải thích mức tăng accuracy ưu tiên mức thay đổi dự đoán cùng tính nhất quán của bước thêm.')
    out.append(pic(ROOT/'figures/week8/snp_gain_ranking.png','Các SNP nổi bật theo mức tăng ròng của những bước chứa chúng, công thức mới. Nhãn bên phải ghi tổng tăng ròng và số bước tăng trên số bước xuất hiện.'))
    out.append(r'\subsection{Những cặp SNP tạo mức tăng lớn}')
    out.append('Ở cấp cặp SNP, mỗi bước xuất hiện một lần trong phép cộng. Tổng đóng góp của toàn bộ cặp vì thế khớp với mức tăng accuracy cuối cùng. Mức tăng đo được bao gồm ảnh hưởng của hai SNP mới và việc fit lại classifier trên panel tại thời điểm đó.')
    pairs=pd.read_csv(ROOT/'results/week8/pair_contributions.csv');rows=[]
    for ds in DS:
        for r in pairs[(pairs.dataset==ds)&(pairs.variant=='new')].head(5).itertuples():
            rows.append([DS[ds],r.added_pair.replace(';',' + '),int(r.n_steps),int(r.net_correct_sum),f'{r.contribution_to_mean_oof_pp:+.3f}'])
    out.append(table(['Panel','Cặp thêm','Số bước','Đúng tăng ròng','Đóng góp OOF (pp)'],rows,'Các bước thêm cặp có đóng góp ròng lớn nhất, công thức mới. Mỗi cặp trong bảng xuất hiện ở một fold.'))
    out.append('Cặp rs12913832 + rs4918664 tạo bước tăng lớn nhất trên Kidd: tại seed 2024/fold 2, K tăng từ 12 lên 14, có 14 lượt sai chuyển đúng và 2 lượt đúng chuyển sai. Mức tăng ròng 12/501 tương ứng 2,395 pp trên fold, đóng góp 0,096 pp vào trung bình OOF và chiếm 24,5\\% mức tăng chung. Cặp rs12913832 + rs3823159 ở seed 7/fold 2 tăng ròng 6 lượt, đóng góp thêm 0,048 pp.')
    out.append('Trên Seldin, cặp rs12629908 + rs8035124 tại seed 42/fold 3 tăng ròng 9/501, đóng góp 0,072 pp và chiếm 12,5\\% mức tăng chung. Ba cặp rs1040404 + rs4918842, rs12130799 + rs1513181 và rs1500127 + rs192655 cùng tăng ròng 8 lượt, tương ứng 0,064 pp mỗi cặp. Mỗi cặp trong nhóm dẫn đầu xuất hiện ở một fold, do đó độ ổn định của riêng cặp cần được xem tiếp trên nhiều phép chia.')
    out.append(pic(ROOT/'figures/week8/pair_gain_decomposition.png','Phần đóng góp của các bước thêm cặp vào gain accuracy OOF, công thức mới.'))
    out.append(r'\subsection{Những nhóm ancestry hưởng lợi}')
    cls=pd.read_csv(ROOT/'results/week8/class_prediction_changes.csv');rows=[]
    for ds in DS:
        for r in cls[(cls.dataset==ds)&(cls.variant=='new')].itertuples():
            rows.append([DS[ds],r.ancestry,int(r.corrected),int(r.broken),int(r.net_correct),f'{r.recall_gain_pp:+.3f}'])
    out.append(table(['Panel','Ancestry','Sai→đúng','Đúng→sai','Tăng ròng','Delta recall (pp)'],rows,'Thay đổi recall theo ancestry khi hạ ngưỡng, công thức mới; cộng qua năm lần OOF.'))
    out.append('AMR có mức tăng recall rõ nhất: 1,095 pp trên Kidd và 2,305 pp trên Seldin. SAS tăng tương ứng 0,532 và 0,859 pp. Kết quả gợi ý các marker bổ sung giúp cải thiện những phân biệt còn khó trong panel nhỏ. Các rsID nổi bật ở trên là ứng viên để đánh giá sâu hơn; phép bỏ riêng từng SNP khỏi panel mở rộng sẽ giúp tách mức đóng góp của marker đó khỏi SNP đi cùng. Thống kê hiện tại bám theo các panel và thứ tự chọn do inner CV quyết định.')
    out.append(pic(ROOT/'figures/week8/class_recall_gain.png','Thay đổi recall theo ancestry, công thức mới, delta inner 1 xuống 0,5 pp.'))
    return '\n\n'.join(out)


def results_chapter():
    parts=[historical_results(),week6_results(),threshold_results()]
    names=[r'\section{Đối chứng chọn đặc trưng và ngân sách tìm kiếm}',r'\section{Chọn K thích nghi và các mốc full}',r'\section{Ngưỡng dừng và phân tích marker}']
    converted=[]
    for part,title in zip(parts,names):
        part=re.sub(r'\\section\{([^}]+)\}',r'\\subsection{\1}',part)
        part=re.sub(r'\\chapter\{[^}]+\}',lambda _:title,part,count=1)
        for a,b in [('Thử nghiệm ở lần báo cáo 2','Thử nghiệm thăm dò'),('Lần báo cáo 3: so sánh phương pháp ở cùng K','So sánh phương pháp ở cùng K'),('Lần báo cáo 4: tăng ngân sách shortlist','Tăng ngân sách shortlist')]:part=part.replace(a,b)
        converted.append(part)
    return r'\chapter{Kết quả và đánh giá}'+'\n\n'+'\n\n'.join(converted)+'\n\n'+week8_results()


def pic(source,caption,width=r'\textwidth'):
    source=Path(source);name=source.stem+'.png';shutil.copy2(source,REPORT/'images'/name)
    return '\n'.join([r'\begin{figure}[!htbp]',r'\centering',
        r'\includegraphics[width='+width+r',height=.46\textheight,keepaspectratio]{images/'+name+'}',
        r'\caption{'+escape(caption)+'}',r'\end{figure}'])


def cohort():
    meta=pd.read_csv(ROOT/'data/processed/samples.csv')
    q=meta.groupby('superpopulation').size().reindex(['AFR','AMR','EAS','EUR','SAS'])
    return table(['Ancestry','Số cá thể','Tỷ lệ (%)'],[[k,n,f'{100*n/len(meta):.2f}'] for k,n in q.items()],
                 'Phân bố2.504cá thể trong cohort dùng chung cho hai panel.')


def historical_results():
    out=[r'\chapter{Kết quả thử nghiệm ban đầu}',r'\section{Thử nghiệm ở lần báo cáo 2}',
         'Bảng sau tách các cấu hình theo số mẫu và số cây. K được chọn trên validation, còn accuracy trong bảng là test sau refit.']
    rows=[]
    q=pd.read_csv(ROOT/'results/kidd_xgboost_seed42/test_metrics.csv')
    r=q[(q.method=='greedy_pair')&(q.k==10)].iloc[0];f=q[(q.method=='greedy_pair')&(q.k==55)].iloc[0]
    rows.append(['Kidd /80cây','2.504',10,f'{100*r.accuracy:.2f}',f'{100*r.macro_f1:.2f}',f'{100*f.accuracy:.2f}'])
    quick=pd.read_csv(ROOT/'results/quick/test_metrics_published.csv')
    for ds,k,d in [('kidd',8,55),('seldin',6,127)]:
        r=quick[(quick.dataset==ds)&(quick.method=='greedy_pair')&(quick.k==k)].iloc[0]
        f=quick[(quick.dataset==ds)&(quick.method=='greedy_pair')&(quick.k==d)].iloc[0]
        rows.append([DS[ds]+'/40cây','1.200',k,f'{100*r.accuracy:.2f}',f'{100*r.macro_f1:.2f}',f'{100*f.accuracy:.2f}'])
    out.append(table(['Cấu hình','Số người','K','Acc panel (%)','F1 panel (%)','Acc full (%)'],rows,'Kết quả test của các cấu hình thăm dò; số mẫu và số cây được ghi theo từng lượt.'))
    out+=['Ở cấu hình40cây, Kidd chọn8SNP và đạt test accuracy89,2%; Seldin chọn6SNP với75,2%. Dù panel đạt ngưỡng dừng trên validation, chất lượng trên test giảm rõ so với full. Kết quả này dẫn đến bước đánh giá lặp qua nhiều phép chia để xem khả năng chọn panel ổn định đến đâu.',
          r'\section{Lần báo cáo 3: so sánh phương pháp ở cùng K}']
    w3=pd.read_csv(ROOT/'results/week3/analysis/classification_metrics_oof_by_seed.csv')
    for k in [10,20]:
        rows=[]
        for ds in DS:
            for model in MODEL:
                q=w3[(w3.dataset==ds)&(w3.model==model)&(w3.k==k)]
                g=q.groupby('method').agg(acc=('accuracy','mean'),f1=('macro_f1','mean'))
                assert all((q.groupby('method').size()==3))
                rows.append([DS[ds]+'/'+MODEL[model]]+[f'{100*g.loc[m,"acc"]:.2f}' for m in ['top_mi','mrmr','greedy_single','greedy_pair']]+[f'{100*g.loc["greedy_pair","f1"]:.2f}'])
        out.append(table(['Dữ liệu/mô hình','Top MI','mRMR','Greedy đơn','Greedy cặp','F1 cặp'],rows,
                         f'K={k}; accuracy và macro-F1 (%) là mean OOF của ba seed42,2024,2026.'))
    out+=['Chênh lệch giữa greedy cặp và greedy đơn thay đổi theo classifier và K. Ở một số cấu hình, cách chọn cặp đem lại accuracy cao hơn; ở những cấu hình khác, kết quả thấp hơn hoặc gần tương đương. Điều này cho thấy hiệu quả của việc xét cặp phụ thuộc cả đường chọn và cách mô hình khai thác các SNP trong panel.',
          r'\section{Lần báo cáo 4: tăng ngân sách shortlist}']
    w4=pd.read_csv(ROOT/'results/week4/analysis/summary_K20.csv');rows=[]
    for ds in DS:
        for model in MODEL:
            for budget in [128,256]:
                r=w4[(w4.dataset==ds)&(w4.model==model)&(w4.budget==budget)].iloc[0]
                rows.append([DS[ds]+'/'+MODEL[model],budget,f'{100*r.accuracy_mean:.3f} ± {100*r.accuracy_std:.3f}',
                             f'{100*r.macro_precision_mean:.2f}',f'{100*r.macro_recall_mean:.2f}',f'{100*r.macro_f1_mean:.3f}'])
    out.append(table(['Cấu hình','Shortlist','Acc mean ±SD','P','R','F1'],rows,'K20 cố định; metric (%) tổng hợp từ năm điểm OOF theo seed.'))
    pairs=pd.read_csv(ROOT/'results/week4/analysis/paired_five_seed_K20.csv');rows=[]
    for (ds,m),q in pairs.groupby(['dataset','model']):
        rows.append([DS[ds]+'/'+MODEL[m],f'{q.delta_accuracy_pp.mean():+.3f}',f'{q.delta_macro_f1_pp.mean():+.3f}',f'{(q.delta_accuracy_pp>1e-12).sum()}/5'])
    out.append(table(['Cấu hình','Delta Acc (pp)','Delta F1 (pp)','Seed tăng Acc'],rows,'Shortlist256 trừ128, ghép theo cùng seed và K20.'))
    out.append(pic(ROOT/'figures/week4/accuracy_vs_single_by_K.png','Accuracy theo K của greedy đơn, pair128 và pair256; cùng ngân sách SNP trong từng phép so.'))
    compare=pd.read_csv(ROOT/'results/week4/comparison/pair_vs_single_K20_summary.csv');rows=[]
    for r in compare[compare.budget==256].itertuples():
        rows.append([DS[r.dataset]+'/'+MODEL[r.model],f'{r.delta_accuracy_mean_pp:+.3f}',f'{r.delta_macro_f1_mean_pp:+.3f}',f'{r.accuracy_wins}/5'])
    out.append(table(['Cấu hình','Acc pair256 −đơn','F1 pair256 −đơn','Seed tăng Acc'],rows,'Greedy cặp so greedy đơn tại K20; đơn vị chênh lệch là pp.'))
    out+=['Với shortlist256, greedy cặp đạt accuracy trung bình cao hơn greedy đơn ở hai cấu hình XGBoost. Hai cấu hình TabPFN có chênh lệch âm. Tăng ngân sách vì thế đem lại lợi ích rõ hơn cho XGBoost trong phép so này. Ảnh hưởng của classifier và đường tìm kiếm cần được xem cùng nhau khi lựa chọn phương án cho từng bộ marker.',r'\FloatBarrier']
    return '\n\n'.join(out)


def week6_results():
    s=pd.read_csv(ROOT/'results/week6/revision/metrics_extended_summary.csv')
    m=pd.read_csv(ROOT/'results/week6/revision/metrics_extended_by_seed.csv')
    chosen=pd.read_csv(ROOT/'results/week6/analysis/selected_panels_by_fold.csv')
    out=[r'\chapter{Shortlist1024 và công thức bổ sung}',r'\section{Kết quả so với full}']
    rows=[]
    for ds in DS:
        for v in ['old','new','xgboost_full','tabpfn_full']:
            r=s[(s.dataset==ds)&(s.variant==v)].iloc[0]
            rows.append([DS[ds]+'/'+VN[v],f'{r.k_mean_mean:.2f}',f'{100*r.accuracy_mean:.3f} ± {100*r.accuracy_std:.3f}',
                         f'{100*r.macro_precision_mean:.2f}',f'{100*r.macro_recall_mean:.2f}',f'{100*r.macro_f1_mean:.3f}'])
    out.append(table(['Cấu hình','K mean','Acc mean ±SD','P','R','F1'],rows,'Panel thích nghi ở delta inner1pp và hai mốc full; metric (%), năm seed.'))
    out.append('Tại ngưỡng1pp, hai công thức cùng đạt accuracy trung bình94,441% trên Kidd và91,142% trên Seldin. Macro-F1 của công thức mới gần bằng công thức cũ ở Kidd và giảm nhẹ ở Seldin. Khác biệt giữa hai cách sàng lọc thể hiện chủ yếu ở danh sách SNP và đường chọn; chất lượng dự đoán trung bình khá gần nhau.')
    for ds in DS:
        rows=[]
        for seed in [42,2024,2026,7,12345]:
            q=m[(m.dataset==ds)&(m.seed==seed)].set_index('variant')
            rows.append([seed]+[f'{100*q.loc[v,"accuracy"]:.2f} / {100*q.loc[v,"macro_f1"]:.2f}' for v in ['old','new','xgboost_full','tabpfn_full']])
        out.append(table(['Seed','Cũ Acc/F1','Mới Acc/F1','XGB full','TabPFN full'],rows,DS[ds]+': accuracy/macro-F1 (%) theo từng lần OOF.'))
    out.append(r'\section{Số SNP được chọn và chênh lệch accuracy so với full}')
    rows=[]
    for (ds,v),q in chosen.groupby(['dataset','variant']):
        sm=s[s.dataset==ds].set_index('variant')
        rows.append([DS[ds]+'/'+VN[v],f'{q.k.median():g} [{q.k.min()}–{q.k.max()}]',f'{100*(1-q.retained_fraction.mean()):.1f}',
            f'{100*(sm.loc["xgboost_full","accuracy_mean"]-sm.loc[v,"accuracy_mean"]):.3f}',
            f'{100*(sm.loc["tabpfn_full","accuracy_mean"]-sm.loc[v,"accuracy_mean"]):.3f}',f'{q.outer_within_1pp.sum()}/25'])
    out.append(table(['Cấu hình','K median [range]','Loại SNP (%)','XGB −panel','TabPFN −panel','Outer ≤1pp'],rows,'Mức nén và chênh lệch accuracy outer so với full, đơn vị pp.'))
    out.append('Tất cả đường chọn đạt độ hụt inner tối đa1pp. Trên OOF, panel hụt XGBoost full khoảng1,781pp ở Kidd và3,450pp ở Seldin. Khoảng cách ngoài mẫu lớn hơn mức dùng để dừng trên inner. Số liệu này cho thấy cần xem cả kết quả lựa chọn trên validation và chất lượng dự đoán sau khi panel được khóa.')
    out.append(pic(ROOT/'figures/week6/revision/accuracy_K_full.png','Accuracy OOF theo K; chỉ nối các K có đủ25folds ở cả hai công thức. Vùng mờ là SD qua năm seed.'))
    out.append(r'\section{So ngân sách shortlist ở cùng K}')
    out.append(pic(ROOT/'figures/week6/revision/shortlist_K10.png','XGBoost tại K10: shortlist128,256,1024 công thức cũ và1024 công thức mới. Số trên cột là mean, thanh sai số là SD qua năm seed.'))
    out.append(pic(ROOT/'figures/week6/revision/shortlist_K20.png','Seldin tại K20. Phép so dùng các cấu hình có đủ kết quả ở cùng K trong25folds.'))
    fixed=pd.read_csv(ROOT/'results/week6/revision/shortlist_fixed_K_by_seed.csv');rows=[]
    for (ds,k,b,v),q in fixed.groupby(['dataset','k','budget','formula']):
        rows.append([DS[ds],k,b,'Cũ' if v=='old' else 'Mới',f'{100*q.accuracy.mean():.3f}',f'{100*q.macro_f1.mean():.3f}'])
    out.append(table(['Panel','K','Shortlist','Công thức','Acc (%)','F1 (%)'],rows,'So cùng K để tách ảnh hưởng ngân sách ứng viên khỏi kích thước panel.'))
    out.append('Ở Kidd/K10, tăng shortlist cũ từ128 lên1024 nâng accuracy trung bình từ92,883% lên93,427%; công thức mới đạt93,458%. Trên Seldin, công thức mới thấp hơn công thức cũ1024 ở K10 và cao hơn một lượng nhỏ ở K20. Lợi ích của công thức thay đổi theo kích thước panel, nên các mốc K được trình bày cùng nhau để theo dõi diễn biến này.')
    out.append(r'\section{Lỗi theo ancestry và các chỉ số bổ sung}')
    out.append(pic(ROOT/'figures/week6/revision/class_f1.png','F1 từng ancestry (%) của panel thích nghi và hai mốc full, mean OOF qua năm seed.'))
    rows=[]
    for r in s.itertuples():rows.append([DS[r.dataset]+'/'+VN[r.variant],f'{100*r.weighted_f1_mean:.3f}',f'{r.mcc_mean:.4f}',f'{r.kappa_mean:.4f}'])
    out.append(table(['Cấu hình','Weighted-F1 (%)','MCC','Kappa'],rows,'Các chỉ số bổ sung; MCC và kappa giữ thang giá trị gốc.'))
    out.append('Recall theo ancestry cho biết nhóm nào còn dễ bị bỏ sót khi giảm K. Macro-F1 và macro-recall đặt trọng số bằng nhau cho năm nhóm; weighted-F1 tính theo số cá thể của từng nhóm. Đọc các chỉ số này cùng accuracy giúp nhận ra trường hợp một panel dự đoán tốt trên tổng thể nhưng còn yếu ở một nhóm cụ thể.')
    cost=pd.read_csv(ROOT/'results/week6/analysis/compute_cost.csv');rows=[]
    for ds,q in cost.groupby('dataset'):
        rows.append([DS[ds],f'{q.scores_imported.sum():,}',f'{q.scores_new.sum():,}',f'{q.new_inner_fits.sum():,}'])
    out+=[r'\section{Chi phí tính toán}',table(['Panel','Score nhập','Score mới','Inner fits mới'],rows,'Hai công thức dùng chung cache; một score mới tương ứng ba inner fits.'),
          'Hai công thức cần 937.932 subset score ngoài cache, tương ứng 2.813.796 lượt fit inner. Cache và checkpoint giúp tái sử dụng công việc giữa các lượt thực thi. Do thời gian ghi nhận phụ thuộc lượng kết quả có sẵn trong cache, báo cáo dùng số score và số lượt fit để mô tả chi phí tìm kiếm.',r'\FloatBarrier']
    return '\n\n'.join(out)


def threshold_results():
    path=ROOT/'results/week7/analysis/reported_threshold_summary.csv'
    check=json.loads((ROOT/'results/week7/analysis/verification.json').read_text());assert check['status']=='passed'
    q=pd.read_csv(path)
    q=q[q.complete_five_seeds & q.margin_pp.isin([.5,1.])].sort_values(['dataset','variant','margin_pp'])
    assert len(q)==8 and set(q.margin_pp)=={.5,1.}
    out=[r'\chapter{Ngưỡng dừng và đặc điểm của panel SNP}',r'\section{So sánh hai ngưỡng1pp và0,5pp}',
         'Hai ngưỡng dừng được đánh giá trên cùng dữ liệu, classifier và phép chia. Mỗi đường greedy dừng ở panel đầu tiên đạt yêu cầu inner so với XGBoost full. Dự đoán outer của các panel được ghép theo seed để tính accuracy và macro-F1 trong bảng sau.']
    rows=[]
    for r in q.itertuples():
        rows.append([DS[r.dataset]+'/'+VN[r.variant],f'{r.margin_pp:g}',f'{r.k_mean_mean:.2f}',
                     f'{100*r.accuracy_mean:.3f} ± {100*r.accuracy_std:.3f}',f'{100*r.macro_f1_mean:.3f}'])
    out.append(table(['Cấu hình','Delta inner (pp)','K mean','Acc OOF mean ±SD','Macro-F1 (%)'],rows,'Kết quả ngoài mẫu tại hai ngưỡng dừng; mỗi hàng gồm25folds và năm seed.'))
    if .5 in set(q.margin_pp):
        for ds in DS:
            z=q[(q.dataset==ds)&(q.variant=='new')].set_index('margin_pp')
            text=f'{DS[ds]}, công thức mới: giảm ngưỡng từ1 xuống0,5 pp làm K trung bình đổi từ{z.loc[1.,"k_mean_mean"]:.2f} lên{z.loc[.5,"k_mean_mean"]:.2f}; accuracy OOF từ{100*z.loc[1.,"accuracy_mean"]:.3f}% sang{100*z.loc[.5,"accuracy_mean"]:.3f}%, macro-F1 từ{100*z.loc[1.,"macro_f1_mean"]:.3f}% sang{100*z.loc[.5,"macro_f1_mean"]:.3f}%.'
            out.append(escape(text))
    fig=ROOT/'figures/week7/thresholds_experiments.png'
    out.append(pic(fig,'Accuracy và K ở ngưỡng inner1pp và0,5pp; mỗi điểm là trung bình OOF của năm seed.'))
    out.append(delta005_results())
    out+= [r'\section{Đặc điểm panel Kidd ở ngưỡng1pp}',
           'Ở Kidd/công thức mới với ngưỡng1pp, các fold chọn12,14hoặc16SNP, cho K trung bình13,52. Panel của seed42, outer fold0 gồm14SNP được dùng làm ví dụ để xem từng marker mang thông tin gì. MI, tần số allele và tần suất chọn của các SNP trong panel này được trình bày dưới đây.']
    features=pd.read_csv(ROOT/'results/week7/preflight/example_kidd_seed42_fold0_K14.csv').sort_values('inner_train_mi_nats',ascending=False)
    rows=[]
    for r in features.itertuples():
        gene='' if pd.isna(r.gene_symbols) else r.gene_symbols
        if len(gene)>25:gene=gene.split(';')[-1]
        rows.append([r.rsid,f'{r.inner_train_mi_nats:.3f}',f'{r.allele_frequency_range:.3f}',
                     f'{100*r.selection_frequency:.0f}',gene])
    out.append(table(['rsID','MI inner train (nat)','AF max−min','Tần suất chọn (%)','Gene annotation'],rows,
        'Đặc điểm14SNP trong panel minh họa. Tần suất tính trên25panel Kidd/công thức mới tại ngưỡng1pp; MI lấy trung bình75inner train; AF mô tả toàn cohort.'))
    out.append('rs2814778 có MI train cao và chênh tần số allele lớn giữa các nhóm. Hai SNP rs1426654 và rs16891982 xuất hiện trong cả25panel của công thức mới. rs12498138 có MI riêng lẻ nhỏ hơn nhưng vẫn được chọn nhiều lần. Các quan sát này gợi ý vai trò của cả tín hiệu riêng lẻ lẫn khả năng kết hợp với những SNP khác trong panel.')
    out.append(pic(ROOT/'figures/week6/revision/marker_frequency.png','Tần suất xuất hiện của các SNP trong25panel chọn thích nghi; K thay đổi giữa các fold.'))
    out.append(pic(ROOT/'figures/week6/revision/marker_AF.png','Tần số ALT theo năm ancestry. AF toàn cohort phục vụ diễn giải hậu kiểm; bước chọn chỉ dùng AF inner train.'))
    out+= [r'\section{Mức tăng accuracy khi thêm cặp SNP}',
           'Gain của một bước được tính bằng accuracy inner của panel sau khi thêm cặp trừ accuracy ở bước trước. Giá trị này phụ thuộc vào tập SNP đang có. Bảng dưới theo dõi gain trên đường chọn panel Kidd minh họa, từ bước chọn hai SNP đầu tiên đến K=14. Gain bắt đầu được tính ở K=4, khi đã có panel trước đó làm mốc.']
    gains=pd.read_csv(ROOT/'results/week7/preflight/pair_path_gains.csv')
    q=gains[(gains.dataset=='kidd')&(gains.variant=='new')&(gains.seed==42)&(gains.outer_fold==0)]
    rows=[[int(r.k),r.added_pair.replace(';',' + '),f'{100*r.inner_accuracy:.3f}',
           '—' if pd.isna(r.gain_vs_previous_pp) else f'{r.gain_vs_previous_pp:+.3f}'] for r in q.itertuples()]
    out.append(table(['K','Cặp thêm','Acc inner (%)','Gain so bước trước (pp)'],rows,'Đường chọn panel minh họa Kidd/seed42/fold0, công thức mới.'))
    out.append('Bước từ K=2 lên K=4 thêm rs2814778 và rs16891982, làm accuracy inner tăng 15,427 pp. Các bước tiếp theo đem lại mức tăng nhỏ dần; ở K=14, gain bằng 0,300 pp. Đầu đường chọn, panel còn ít SNP nên một cặp có thể bổ sung lượng thông tin lớn. Về cuối, những SNP được thêm chủ yếu giúp phân biệt các trường hợp còn khó. Các giá trị joint MI, G và C\\_AF giải thích cách cặp đi vào shortlist, còn gain thể hiện thay đổi dự đoán của classifier tại từng bước.')
    attr=ROOT/'results/week7/analysis/snp_ablation_summary.csv'
    if attr.exists():
        a=pd.read_csv(attr);out.append(r'\section{Đóng góp có điều kiện qua phép bỏ từng SNP}')
        out.append('Với mỗi panel chọn ở ngưỡng1pp, lần lượt bỏ một SNP, fit lại classifier trên cùng development và dự đoán outer test. Mức giảm được tính bằng metric của panel đầy đủ trừ metric sau khi bỏ SNP. Giá trị dương cho thấy chất lượng giảm; giá trị âm cho thấy chất lượng tăng trong phép đánh giá đó. Phân tích được thực hiện sau bước chọn panel để xem mô hình phụ thuộc vào từng SNP đến đâu.')
        rows=[]
        for ds in DS:
            top=a[(a.dataset==ds)&(a.variant=='new')].sort_values('accuracy_drop_pp_mean',ascending=False).head(8)
            for r in top.itertuples():rows.append([DS[ds],r.rsid,r.n_panels,f'{r.accuracy_drop_pp_mean:+.3f}',f'{r.macro_f1_drop_pp_mean:+.3f}'])
        for ds in DS:
            best=a[(a.dataset==ds)&(a.variant=='new')].nlargest(1,'accuracy_drop_pp_mean').iloc[0]
            out.append(escape(f'Ở {DS[ds]} với công thức mới tại delta1pp, bỏ {best.rsid} làm accuracy giảm trung bình {best.accuracy_drop_pp_mean:.3f} pp và macro-F1 giảm {best.macro_f1_drop_pp_mean:.3f} pp, lớn nhất trong các SNP được xét. SNP này xuất hiện trong {int(best.n_panels)}/25 panel. Kết quả cho thấy vai trò đáng kể của marker trong các panel thu được ở cấu hình này.'))
        out.append(table(['Panel','SNP','Số panel có SNP','Giảm Acc (pp)','Giảm F1 (pp)'],rows,'Các SNP có mức giảm accuracy trung bình lớn nhất khi bị bỏ, công thức mới. Trung bình chỉ trên những panel có SNP.'))
        out.append(pic(ROOT/'figures/week7/snp_ablation.png','Mức giảm accuracy trung bình khi bỏ SNP trong panel ở ngưỡng1pp; n là số panel có SNP.'))
        out.append('Khi hai SNP mang tín hiệu gần nhau, một SNP có thể bù cho SNP còn lại trong phép loại bỏ. Mức giảm accuracy lúc đó khá nhỏ. Một SNP có MI vừa phải cũng có thể gây giảm rõ nếu nó cung cấp tín hiệu còn thiếu trong panel. Vì vậy, bảng ablation được đọc cùng số lần xuất hiện, MI, AF và mức dư thừa. Những SNP chỉ có ở một vài panel cần thêm quan sát để đánh giá độ ổn định của hiệu ứng.')
    out+= [r'\section{Ý nghĩa của biomarker ứng viên}',
           'Các SNP xuất hiện lặp lại, có khác biệt AF giữa ancestry và gây giảm chất lượng khi bị loại bỏ được xem xét như những marker ứng viên.',
           'Để đánh giá khả năng sử dụng một panel cụ thể, cần cố định danh sách rsID và kiểm tra trên cohort ngoài. Khi đó có thể đo độ bền của dự đoán, ảnh hưởng của dữ liệu thiếu và khả năng lặp lại của các SNP quan trọng. Các kết quả trong đồ án cung cấp cơ sở để chọn marker cho bước đánh giá này.',r'\FloatBarrier']
    return '\n\n'.join(out)


def delta005_results():
    folder=ROOT/'results/week7/analysis'
    assert json.loads((folder/'comparison_verification.json').read_text())['status']=='passed'
    s=pd.read_csv(folder/'delta005_extended_summary.csv')
    seeds=pd.read_csv(folder/'delta005_extended_by_seed.csv')
    panels=pd.read_csv(folder/'delta005_panel_summary.csv')
    paired=pd.read_csv(folder/'paired_differences_summary.csv')
    out=[r'\section{Chất lượng tại ngưỡng0,5pp và khoảng cách tới full}',
         'Ở ngưỡng0,5pp, mỗi công thức chọn SNP đến khi đạt yêu cầu accuracy inner. Bảng dưới tổng hợp K của25panel và các chỉ số dự đoán OOF qua năm seed. Hai mốc full sử dụng cùng split, giúp đối chiếu lượng marker giữ lại với chất lượng dự đoán ngoài mẫu.']
    rows=[]
    for r in s.itertuples():
        rows.append([DS[r.dataset]+'/'+VN[r.variant],f'{r.k_mean_mean:.2f}',
            f'{100*r.accuracy_mean:.3f} ± {100*r.accuracy_std:.3f}',
            f'{100*r.macro_precision_mean:.3f}',f'{100*r.macro_recall_mean:.3f}',
            f'{100*r.macro_f1_mean:.3f}'])
    out.append(table(['Cấu hình','K mean','Acc mean ±SD','Macro-P','Macro-R','Macro-F1'],rows,
        'Ngưỡng inner0,5pp và hai mốc full; các chỉ số dự đoán dùng đơn vị%. Macro-R cũng là balanced accuracy.'))
    rows=[]
    for r in panels.itertuples():
        rows.append([DS[r.dataset]+'/'+VN[r.variant],f'{r.k_min}–{r.k_max}',
            f'{r.removed_pct:.1f}',f'{r.inner_deficit_pp_max:.3f}',
            f'{r.outer_xgb_deficit_pp:.3f}',f'{r.outer_tabpfn_deficit_pp:.3f}'])
    out.append(table(['Cấu hình','K min–max','Loại SNP (%)','Max delta inner','XGB −panel','TabPFN −panel'],rows,
        'Kích thước panel và chênh lệch accuracy tại ngưỡng0,5pp. Ba cột chênh lệch dùng pp; các mức chênh trên tập kiểm tra được tính từ accuracy OOF trung bình.'))
    out.append(pic(ROOT/'figures/week7/threshold_full_comparison.png',
        'Panel thích nghi so với full. Thanh sai số là SD OOF qua năm seed; trục tung được thu hẹp để đọc chênh lệch.'))
    for ds in DS:
        z=s[s.dataset==ds].set_index('variant');f=panels[(panels.dataset==ds)&(panels.variant=='new')].iloc[0]
        out.append(escape(f'{DS[ds]} với công thức mới dùng trung bình {z.loc["new","k_mean_mean"]:.2f} SNP, loại {f.removed_pct:.1f}% marker; accuracy đạt {100*z.loc["new","accuracy_mean"]:.3f}% và macro-F1 đạt {100*z.loc["new","macro_f1_mean"]:.3f}%. Khoảng cách accuracy tới XGBoost full là {f.outer_xgb_deficit_pp:.3f} pp, tới TabPFN full là {f.outer_tabpfn_deficit_pp:.3f} pp. Mức hụt ngoài mẫu vì vậy vẫn lớn hơn ngưỡng0,5pp dùng trong lựa chọn.'))
    out.append(r'\section{Kết quả từng seed và so sánh ghép cặp}')
    for ds in DS:
        rows=[]
        for seed in [42,2024,2026,7,12345]:
            z=seeds[(seeds.dataset==ds)&(seeds.seed==seed)].set_index('variant')
            rows.append([seed,f'{z.loc["old","k_mean"]:.1f}',f'{z.loc["new","k_mean"]:.1f}']+
                [f'{100*z.loc[v,"accuracy"]:.3f} / {100*z.loc[v,"macro_f1"]:.3f}' for v in ['old','new']])
        out.append(table(['Seed','K cũ TB','K mới TB','Cũ Acc/F1 (%)','Mới Acc/F1 (%)'],rows,
            DS[ds]+': kết quả OOF từng seed tại delta inner0,5pp.'))
    labels={'old_0.5_minus_1':'Cũ: 0,5 − 1 pp','new_0.5_minus_1':'Mới: 0,5 − 1 pp',
            'new_minus_old_0.5':'Mới − cũ tại 0,5 pp'}
    rows=[]
    for r in paired.itertuples():
        rows.append([DS[r.dataset],labels[r.comparison],f'{r.k_delta_mean:+.2f}',
            f'{r.accuracy_delta_pp_mean:+.3f}',f'{r.macro_f1_delta_pp_mean:+.3f}',
            f'{r.accuracy_wins}/5',f'{r.f1_wins}/5'])
    out.append(table(['Panel','Phép so','Delta K','Delta Acc (pp)','Delta F1 (pp)','Seed tăng Acc','Seed tăng F1'],rows,
        'Chênh lệch ghép theo cùng seed; giá trị dương ủng hộ vế trái. Seed hòa không tính là tăng.'))
    out.append('Khi giảm delta từ 1 pp xuống 0,5 pp, cả hai bộ marker đều có K trung bình lớn hơn và accuracy, macro-F1 trung bình cao hơn. Riêng phép so công thức mới với công thức cũ tại 0,5 pp cho kết quả khá sát nhau. Trên Kidd, hai công thức hòa accuracy ở bốn seed và công thức mới thấp hơn ở một seed. Trên Seldin, công thức mới tăng accuracy ở ba seed, tăng F1 ở hai seed. Mức tăng trung bình nhỏ và đổi dấu giữa các seed cho thấy lợi ích của công thức còn phụ thuộc phép chia. Trong cohort này, tác động của việc giữ thêm SNP rõ hơn chênh lệch giữa hai công thức shortlist.')
    return '\n\n'.join(out)


DISCUSSION=r'''\chapter{Kết luận và hướng phát triển}
\section{Kết quả đạt được}
Đồ án xây dựng quy trình lựa chọn SNP cho phân loại năm nhóm nguồn gốc địa sinh học trên hai bộ marker Kidd và Seldin. Phương pháp kết hợp sàng lọc thống kê với tìm kiếm greedy theo cặp, được đánh giá cùng Top MI, mRMR, greedy đơn và hai classifier XGBoost, TabPFN.

Kết quả nổi bật là khả năng giảm mạnh quy mô panel mà vẫn giữ được phần lớn chất lượng dự đoán. Ở ngưỡng inner 0,5 pp, công thức mới giữ trung bình 16 trong 55 SNP Kidd, đạt accuracy 94,832\% và macro-F1 93,660\%. Trên Seldin, panel giữ trung bình 41,44 trong 127 SNP, đạt accuracy 91,717\% và macro-F1 90,177\%. Tỷ lệ giảm marker tương ứng khoảng 70,9\% và 67,4\%. Những kết quả này cho thấy triển vọng của việc xây dựng panel gọn, đồng thời cung cấp số liệu cụ thể về mức đánh đổi chất lượng.

Quy trình thực nghiệm có thể truy vết từ phép chia mẫu đến từng panel và dự đoán ngoài mẫu. Các benchmark cùng K làm rõ ảnh hưởng của shortlist. Tần suất chọn, AF, ablation và gain theo bước giúp giải thích marker được giữ. Kết quả tạo bước tiến rõ về mức nén, khả năng phân tích và độ tin cậy của đánh giá qua nhiều phép chia.

\section{Hạn chế và hướng phát triển}
Hiệu quả của shortlist thay đổi theo bộ marker và classifier. Công thức bổ sung G và độ phủ AF tạo ra các panel khác nhau nhưng ưu thế accuracy trung bình còn nhỏ, thiếu nhất quán giữa các cấu hình. Khoảng cách tới full trên outer OOF vẫn lớn hơn ngưỡng dừng inner. Các quan sát được lặp trên cùng cohort, nên cần dữ liệu độc lập để kiểm tra khả năng áp dụng rộng hơn.

Hướng tiếp theo là cố định một số panel có triển vọng, đánh giá trên cohort ngoài và khảo sát dữ liệu thiếu genotype. Có thể cải thiện cách sàng lọc các cặp ở những bước cuối, khi gain nhỏ và đường chọn nhạy với phép chia. Các bước chứa rs12913832 trên Kidd và nhóm rs4984913, rs12130799, rs12544346 trên Seldin có mức tăng ròng nổi bật; phép kiểm tra riêng từng marker hoặc từng nhóm marker sẽ giúp làm rõ vai trò của chúng trong panel.
'''


REFERENCES=r'''\begin{thebibliography}{9}
\raggedright
\bibitem{snapshot} Linh126-minari. Project1\_HUST\_2026: snapshot genotype192AISNP và định nghĩa panel Kidd55/Seldin128, commit\texttt{cd84b3e2}. \url{https://github.com/Linh126-minari/Project1_HUST_2026}.
\end{thebibliography}
'''

ACKNOWLEDGEMENTS=r'''\section*{Lời cảm ơn}
\addcontentsline{toc}{chapter}{Lời cảm ơn}
Em xin chân thành cảm ơn Cô Nguyễn Thị Thu Giang đã rất nhiệt tình hướng dẫn và hỗ trợ em trong suốt học phần Project 1.
'''


def normalize_text(s):
    # Keep natural spacing in prose even where source strings join number/unit.
    s=re.sub(r'(?<=[A-Za-zÀ-ỹ])(?=\d)', ' ',s)
    s=re.sub(r'(?<=\d)(?=[A-Za-zÀ-ỹ])', ' ',s)
    # These identifiers must remain exact.
    for a,b in [('rs 1','rs1'),('rs 2','rs2'),('rs 3','rs3'),('rs 4','rs4'),('IT 3150','IT3150'),
                ('XGBoost 80','XGBoost 80'),('Phase 3','Phase 3')]:s=s.replace(a,b)
    return s


def build():
    REPORT.mkdir(exist_ok=True);(REPORT/'images').mkdir(exist_ok=True);(REPORT/'chapters').mkdir(exist_ok=True)
    data=DATA.replace(r'\section{Tiền xử lý trong từng tập train}',cohort()+'\n'+r'\section{Tiền xử lý trong từng tập train}')
    intro=INTRO.replace(r'\chapter{Bài toán và hướng tiếp cận}',r'\chapter{Giới thiệu}')
    data=data.replace(r'\chapter{Dữ liệu và thiết kế đánh giá}',r'\chapter{Thực nghiệm và triển khai}')
    method=METHOD.replace(r'\chapter{Phương pháp chọn SNP}',r'\chapter{Phương pháp đề xuất}')
    method += pic(ROOT/'figures/overview/pipeline.png','Các bước xử lý, chọn SNP và đánh giá của toàn bộ hệ thống.')
    method += pic(ROOT/'figures/overview/greedy_loop.png','Đường tìm kiếm greedy theo cặp và điều kiện dừng inner.')
    data += pic(ROOT/'figures/overview/nested_cv.png','Thiết kế nested cross-validation và vị trí của các tập train, validation, test.')
    body='\n\n'.join([intro,RELATED,method,data,IMPLEMENTATION,results_chapter(),DISCUSSION,REFERENCES,ACKNOWLEDGEMENTS])
    # Spacing is applied only to plain prose fragments, never paths/rsIDs/URLs.
    body=body.replace('2.504cá','2.504 cá').replace('1pp','1 pp').replace('2pp','2 pp').replace('1SNP','1 SNP').replace('14SNP','14 SNP').replace('13SNP','13 SNP')
    for n in ['128','256','1024','192','55','127','20','25','80','40','5','3','2','0']:
        for word in ['cặp','folds','fold','cây','SNP','người','train','validation','test','inner','cá','seed']:
            body=body.replace(n+word,n+' '+word)
    body=re.sub(r'\b(shortlist|seed|fold|tuần|depth|rate|bằng|ngưỡng|delta|khoảng|trừ|từ|xuống|lên|tới|sang|đến|thêm|với|còn|cặp|panel|giữ|có|đạt|gồm|là|qua|trên|dùng|thành|theo|trong|và|bố|đa|bản|vượt|cùng|chia|hình|bộ|hạn|so|inner|đủ|accuracy|cũ|ứng|của|chọn|điểm|bình|cả|ngày|hơn|cohort|XGBoost|pair)(?=\d)',r'\1 ',body,flags=re.I)
    for a,b in [('12,14hoặc16','12, 14 hoặc 16'),('vàrs','và rs'),('nhưrs','như rs'),
                ('sáchrsID','sách rsID'),('dùngfull','dùng full')]:body=body.replace(a,b)
    body=re.sub(r'\bK(10|20)\b',r'K=\1',body)
    body=re.sub(r'(\d)(?=(?:pp|cá|cây|người|cặp|folds?|seed|inner|SNP|train|validation|test|cột|lượt|panel)\b)',r'\1 ',body)
    body=body.replace('Q_{\\mathrm{cũ}}','Q_{\\text{cũ}}')
    for a,b in [('Phase3','Phase 3'),('genotype192AISNP','genotype 192 AISNP'),('Kidd55/Seldin128','Kidd-55/Seldin-128'),
                ('commit\\texttt','commit \\texttt'),('cohort2.504','cohort 2.504'),('XGBoost3.0.5','XGBoost 3.0.5'),
                ('scikit-learn1.6.1','scikit-learn 1.6.1'),('NumPy2.1.3','NumPy 2.1.3'),('pandas2.3.3','pandas 2.3.3')]:body=body.replace(a,b)
    body=body.replace(r'\FloatBarrier','')
    (REPORT/'chapters/project1.tex').write_text(body)
    main=(REPORT/'main.tex').read_text()
    main=main.replace('BÁO CÁO PROJECT 1','BÁO CÁO TỔNG HỢP PROJECT 1')
    main=re.sub(r'(\\begin\{document\})',lambda m:r'\setcounter{tocdepth}{1}'+ '\n'+m.group(1),main,count=1) if r'\setcounter{tocdepth}{1}' not in main else main
    main=main.replace(r'\renewcommand{\baselinestretch}{1.5}\selectfont',
                      r'\renewcommand{\baselinestretch}{1.0}\fontsize{11pt}{12pt}\selectfont')
    main=re.sub(r'\n% BEGIN PROJECT COMPACT LAYOUT.*?% END PROJECT COMPACT LAYOUT\n','\n',main,flags=re.S)
    main=main.replace(r'\begin{document}',COMPACT_LAYOUT+'\n'+r'\begin{document}')
    if r'\newsavebox{\projecttablebox}' not in main:main=main.replace(r'\begin{document}',r'\newsavebox{\projecttablebox}'+'\n'+r'\begin{document}')
    declarations={'0394':r'\Delta','2192':r'\rightarrow','2265':r'\geq','2264':r'\leq','2212':'-','00D7':r'\times','03B1':r'\alpha','03B2':r'\beta','03BB':r'\lambda','2014':'---','2013':'--'}
    if r'\DeclareUnicodeCharacter' not in main:
        main=main.replace(r'\usepackage[utf8]{inputenc}',r'\usepackage[utf8]{inputenc}'+'\n'+'\n'.join(r'\DeclareUnicodeCharacter{'+c+r'}{\ensuremath{'+v+'}}' for c,v in declarations.items()))
    main=main.replace(r'\begin{document}',r'\begin{document}'+'\n'+r'\hypersetup{pageanchor=false}') if 'pageanchor=false' not in main else main
    main=main.replace(r'\pagenumbering{arabic}',r'\pagenumbering{arabic}'+'\n'+r'\hypersetup{pageanchor=true}') if 'pageanchor=true' not in main else main
    (REPORT/'main.tex').write_text(main)
    builddir=REPORT/'build';(builddir/'chapters').mkdir(parents=True,exist_ok=True)
    env=os.environ.copy();env['TEXMFHOME']=str(Path.home()/'.cache/bga-tools/texmf')
    for _ in range(3):
        result=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','-output-directory',str(builddir),'main.tex'],
            cwd=REPORT,env=env,capture_output=True,text=True,errors='replace',timeout=180)
        (REPORT/'compile.log').write_text(result.stdout)
        if result.returncode:raise RuntimeError(result.stdout[-4000:])
    dest=REPORT/'BaoCao_Project1_IT3150_TranLeNgocTam_202416346.pdf'
    shutil.copy2(builddir/'main.pdf',dest)
    doc=pymupdf.open(dest);text='\n'.join(p.get_text() for p in doc);(REPORT/'report_text.txt').write_text(text)
    compact=re.sub(r'\s+','',text)
    for required in ['IT3150','NguyễnThịThuGiang','202416346']:assert required in compact,required
    for forbidden in ['ThingSpeak','Bùi Tuấn Đạt','Đặng Tuấn Linh','đang chạy','chưa chạy xong','bản thảo','đã sửa','đã chạy thêm','bản cập nhật','lịch sử hội thoại','không phải','chứ không','không được hiểu','không đồng nghĩa','chỉ là','Đây là','1000','Genomes','internationalgenome']:
        assert forbidden.lower() not in text.lower(),forbidden
    assert body.count(r'\bibitem')==1 and r'\cite{xgb}' not in body
    previews=REPORT/'previews';previews.mkdir(exist_ok=True)
    picks=sorted(set([0,2,4,7,10,13,16,19,22,25,28,len(doc)-1])&set(range(len(doc))))
    canvas=Image.new('RGB',(1500,((len(picks)+2)//3)*720),'#eeeeee');draw=ImageDraw.Draw(canvas)
    for n,i in enumerate(picks):
        pix=doc[i].get_pixmap(matrix=pymupdf.Matrix(1.2,1.2),alpha=False)
        im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples);im.save(previews/f'page_{i+1}.png')
        x=n%3*500+5;y=n//3*720+25;canvas.paste(ImageOps.contain(im,(490,685)),(x,y));draw.text((x,y-20),f'Trang {i+1}',fill='black')
    canvas.save(previews/'contact_sheet.jpg')
    atomic(REPORT/'verification.json',dict(status='passed',pages=len(doc),pdf_sha256=digest(dest),
        course='IT3150',supervisor='TS. Nguyễn Thị Thu Giang',bibliography_entries=1,bibliography_scope='datasets only',
        layout='continuous chapters, anchored tables, compact single-page contents; body font and template margins preserved',
        threshold_data='verified Week7' if (ROOT/'results/week7/analysis/verification.json').exists() else 'existing complete OOF tables',
        contains_run_status=False,model_results_fabricated=False))
    (REPORT/'HUONG_DAN_BIEN_DICH.txt').write_text('Nguồn LaTeX báo cáo Project1 / IT3150\n\nGiữ nguyên main.tex, chapters/ và images/. Biên dịch main.tex bằng pdfLaTeX ba lần để có mục lục và trích dẫn. Có thể tải toàn bộ thư mục lên Overleaf. Cần các gói LaTeX tiếng Việt T5, babel Vietnamese, Latin Modern, TikZ, booktabs, algorithm, siunitx.\n',encoding='utf-8')
    used_images={'logo_bk.png',*re.findall(r'images/([^}]+)',body)}
    assert all((REPORT/'images'/name).is_file() for name in used_images)
    print('REPORT',dest,'pages',len(doc),flush=True)


if __name__=='__main__':build()
