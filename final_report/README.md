# Báo cáo tổng kết (LaTeX)

Báo cáo tổng kết cuối kỳ, trình bày theo format của một bài báo khoa học. Template: `IEEEtran` (2-column).

## Cấu trúc

- `final_report.tex` — file chính: tóm tắt, include các section, tài liệu tham khảo.
- `sections/` — mỗi file một section: `introduction`, `related_work`, `problem_formulation`, `method`, `experiments`, `discussion`, `limitations`, `conclusion`, `contributions` (phân công và mức độ hoàn thành).
- `refs.bib` — tài liệu tham khảo (BibTeX).
- `final_report.pdf` — bản PDF để nộp.

## Biên dịch

```bash
cd final_report
latexmk -pdf final_report.tex
# hoặc: pdflatex final_report.tex && bibtex final_report && pdflatex final_report.tex && pdflatex final_report.tex
```

## Quy ước

- Số thập phân dùng dấu `.`, phần nghìn dùng dấu `,` (trong LaTeX viết `6{,}617`), giống slides.
- Chỉ điền số khi có kết quả thật, không để placeholder trong bản nộp.
