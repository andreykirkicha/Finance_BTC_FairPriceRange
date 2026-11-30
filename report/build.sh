#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [[ "${1:-}" == "clean" ]]; then
  rm -rf build report.pdf
  echo "Очищено: report/build, report/report.pdf"
  exit 0
fi

command -v lualatex >/dev/null 2>&1 || {
  echo "Ошибка: lualatex не найден" >&2
  exit 1
}

command -v python3 >/dev/null 2>&1 || {
  echo "Ошибка: python3 не найден" >&2
  exit 1
}

echo "Генерация графиков..."
python3 make_market_charts.py

mkdir -p build

for pass in 1 2; do
  echo "LuaLaTeX, проход ${pass}/2..."
  lualatex \
    -interaction=nonstopmode \
    -halt-on-error \
    -file-line-error \
    -output-directory=build \
    main.tex
done

cp build/main.pdf report.pdf
echo "Готово: report/report.pdf"
