# Báo cáo phát hiện mâu thuẫn trong CV

as_of 2026-11-01. Phát hiện chỉ gắn cờ để người duyệt xem, không kết luận gian lận.

## Bộ có nhãn

### A. fake_cv (mẫu lập trình sẵn)

48 CV. CV sạch bị gắn cờ: 0/6.

| Luật | Có (nhãn) | Bắt đúng | Bỏ sót | Cờ thừa (nhãn khác) |
|---|---|---|---|---|
| future_date | 6 | 6 | 0 | 0 |
| reversed_range | 6 | 6 | 0 | 0 |
| overlap | 6 | 6 | 0 | 0 |
| years_mismatch | 6 | 6 | 0 | 8 |
| skill_years_exceeds | 6 | 6 | 0 | 0 |

### B. fake_cv_llm (LLM viết)

18 CV. CV sạch bị gắn cờ: 0/3.

| Luật | Có (nhãn) | Bắt đúng | Bỏ sót | Cờ thừa (nhãn khác) |
|---|---|---|---|---|
| future_date | 3 | 3 | 0 | 0 |
| reversed_range | 3 | 3 | 0 | 0 |
| overlap | 3 | 1 | 2 | 0 |
| years_mismatch | 3 | 3 | 0 | 0 |
| skill_years_exceeds | 3 | 3 | 0 | 0 |

### Gộp A + B

| Luật | Recall | Precision |
|---|---|---|
| future_date | 9/9 | 9/9 |
| reversed_range | 9/9 | 9/9 |
| overlap | 7/9 | 7/7 |
| years_mismatch | 9/9 | 9/17 |
| skill_years_exceeds | 9/9 | 9/9 |

## Bộ không nhãn: tỉ lệ CV bị gắn cờ

Không có nhãn nên không tính được precision; xem ví dụ bên dưới để phán đoán cờ đúng hay nhầm.

| Bộ | CV | Bị gắn cờ | future_date | reversed_range | overlap | years_mismatch | skill_years_exceeds |
|---|---|---|---|---|---|---|---|
| demo_cvs | 14 | 3 | 0 | 0 | 3 | 0 | 0 |
| diverse_cv | 48 | 0 | 0 | 0 | 0 | 0 | 0 |
| Resume.csv | 300 | 44 | 0 | 2 | 50 | 2 | 0 |

## Ví dụ cờ trên bộ không nhãn (tối đa 12 mỗi bộ)

| Bộ | CV | Luật | Mức | Chi tiết |
|---|---|---|---|---|
| demo_cvs | 04_Finance-Director_22622351.pdf | overlap | low | '01/2007 to 01/2010' chồng '01/2009 to 01/2012' 13 tháng |
| demo_cvs | 09_Construction-Project-Manager_19364677.pdf | overlap | low | '11/2003 to 08/2008' chồng '08/2005 to Current' 37 tháng |
| demo_cvs | 10_Marketing-PR-Specialist_24710433.pdf | overlap | low | 'January 2003 to January 2005' chồng 'May 2003 to May 2005' 21 tháng |
| Resume.csv | id 73077810 | overlap | low | 'January 2013   to   January 2014' chồng 'January 2013   to   January 2015' 13 tháng |
| Resume.csv | id 49937469 | overlap | low | 'January 2004   to   May 2007' chồng 'May 2004   to   May 2011' 37 tháng |
| Resume.csv | id 17422560 | overlap | low | 'June 2012   to   Current' chồng 'February 2015   to   Current' 142 tháng |
| Resume.csv | id 51769822 | years_mismatch | medium | khai 30 năm, các mốc thời gian chỉ cộng được 15.2 năm |
| Resume.csv | id 26780935 | overlap | low | 'July 2004   to   October 2009' chồng 'August 2004   to   August 2006' 25 tháng |
| Resume.csv | id 19867922 | overlap | low | '08/2008   to   04/2015' chồng '09/2012   to   06/2014' 22 tháng |
| Resume.csv | id 39650734 | overlap | low | '04/2010   to   11/2016' chồng '02/2013   to   Current' 46 tháng |
| Resume.csv | id 39650734 | overlap | low | '04/2010   to   11/2016' chồng '04/2014   to   02/2016' 23 tháng |
| Resume.csv | id 39650734 | overlap | low | '02/2013   to   Current' chồng '04/2014   to   02/2016' 23 tháng |
| Resume.csv | id 18422164 | overlap | low | 'Jul 2013   to   Current' chồng 'Sep 2014   to   Dec 2015' 16 tháng |
| Resume.csv | id 27523575 | overlap | low | 'Nov 2010   to   Jan 2014' chồng 'Aug 2011   to   Dec 2012' 17 tháng |
| Resume.csv | id 39081840 | reversed_range | medium | '04/2012   to   02/2012' kết thúc trước khi bắt đầu |
