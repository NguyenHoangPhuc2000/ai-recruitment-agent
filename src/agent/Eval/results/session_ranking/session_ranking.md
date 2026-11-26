# Xếp hạng CV theo JD của phiên

12 JD thật (2 mỗi ngành) x 60 CV thật Resume.csv (10 mỗi ngành, đọc bằng LLM lõi). CV đúng = cùng ngành với JD (10/60): nhãn thay thế cho độ phù hợp, không phải nhãn người chấm từng cặp. Xếp ngẫu nhiên: P@k = 0.167, AUC = 0,5.

| Cấu hình | P@5 | P@10 | nDCG@10 | MRR | AUC |
|---|---|---|---|---|---|
| session | 0.701 | 0.565 | 0.625 | 0.879 | 0.818 |
| no_half | 0.653 | 0.543 | 0.599 | 0.858 | 0.807 |
| parsed_only | 0.583 | 0.446 | 0.515 | 0.835 | 0.712 |
| text_only | 0.667 | 0.529 | 0.585 | 0.84 | 0.793 |
| tiebreak | 0.817 | 0.658 | 0.727 | 0.958 | 0.883 |
| blend_0.1 | 0.817 | 0.658 | 0.727 | 0.958 | 0.883 |
| blend_0.25 | 0.817 | 0.658 | 0.727 | 0.958 | 0.885 |
| sim_only | 0.917 | 0.792 | 0.846 | 1.0 | 0.936 |

session = như phiên (toàn văn CV, gần giống nửa điểm); no_half = gần giống tính đủ điểm; parsed_only = chỉ hồ sơ đã đọc; text_only = bỏ bước so nghĩa; tiebreak = session + cosine CV-JD chỉ phá hoà; blend_x = điểm + x * cosine; sim_only = chỉ cosine.

## Từng JD (cấu hình session)

| Ngành | JD | Số kỹ năng JD | P@5 | P@10 | nDCG@10 | AUC | Điểm TB CV cùng ngành | Điểm TB CV khác ngành | CV 0 điểm |
|---|---|---|---|---|---|---|---|---|---|
| ACCOUNTANT | Staff Accountant (3884430719) | 9 | 0.7 | 0.665 | 0.721 | 0.94 | 0.383 | 0.154 | 4/60 |
| ACCOUNTANT | Staff Accountant (3884434097) | 6 | 0.8 | 0.635 | 0.715 | 0.89 | 0.375 | 0.112 | 23/60 |
| HR | Human Resources Generalist (3860843120) | 9 | 0.6 | 0.335 | 0.492 | 0.656 | 0.433 | 0.266 | 9/60 |
| HR | Human Resources Generalist (3889712715) | 6 | 1.0 | 0.715 | 0.801 | 0.84 | 0.167 | 0.003 | 51/60 |
| CHEF | Sous Chef (3885112310) | 5 | 0.29 | 0.38 | 0.313 | 0.695 | 0.18 | 0.088 | 32/60 |
| CHEF | Sous Chef (3885113151) | 6 | 0.79 | 0.62 | 0.67 | 0.732 | 0.25 | 0.173 | 1/60 |
| TEACHER | Elementary Music Teacher (3884811786) | 6 | 1.0 | 0.805 | 0.868 | 0.897 | 0.283 | 0.165 | 1/60 |
| TEACHER | Infant/Toddler/Preschool Teacher (3888022657) | 8 | 1.0 | 0.93 | 0.954 | 0.997 | 0.225 | 0.013 | 41/60 |
| INFORMATION-TECHNOLOGY | IT Support Specialist (3884443193) | 9 | 0.62 | 0.4 | 0.507 | 0.783 | 0.372 | 0.219 | 4/60 |
| INFORMATION-TECHNOLOGY | IT Support Specialist (3885853800) | 9 | 0.8 | 0.58 | 0.679 | 0.821 | 0.189 | 0.067 | 20/60 |
| SALES | Sales Representative (3884436765) | 7 | 0.47 | 0.365 | 0.433 | 0.834 | 0.364 | 0.197 | 8/60 |
| SALES | Sales Representative (3884931298) | 8 | 0.34 | 0.35 | 0.343 | 0.726 | 0.212 | 0.15 | 4/60 |
