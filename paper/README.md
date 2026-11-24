# Report (LaTeX, dạng paper khoa học)

Bản nộp cuối kỳ, viết theo format bài báo khoa học (không phải báo cáo đồ án thông
thường). Template: `IEEEtran` (2-column), mặc định theo thống nhất nhóm — **chờ xác
nhận giảng viên**.

## Structure

- `main.tex` — main file, abstract, include các section, bibliography.
- `sections/` — mỗi file một section: `introduction`, `related_work`, `problem_formulation`, `method`, `experiments`, `discussion`, `limitations`, `conclusion`.
- `refs.bib` — citations (BibTeX).

## Compile

```bash
cd paper
latexmk -pdf main.tex
# hoặc: pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

## Target Length

6–8 trang (IEEEtran 2-column).

## Writing Convention

Viết dần theo tiến độ code, không dồn cuối:
- Method viết được ngay sau khi chốt dataset và architecture (Stage 1 xong; không có Stage 2).
- Experiments chỉ điền số khi có kết quả thật — không điền placeholder vào bản nộp cuối.
