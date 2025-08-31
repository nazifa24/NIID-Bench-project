import os
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import PatternFill, Font, Alignment
from openpyxl.chart import LineChart, BarChart, Reference
from openpyxl.formatting.rule import ColorScale, FormatObject, Rule

# ===== CONFIGURATION =====
output_path = os.path.join(os.path.expanduser("~"), "Desktop", "minmax_attack_results.xlsx")

# Min-max attack data
data = {
    "Round": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Accuracy (%)": [39.44, 10.00, 10.00, 10.00, 10.00, 10.00, 10.00, 10.00, 10.00, 10.00],
    "Update Norm": [None, 2.19, 2.27, 2.80, 2.41, 2.69, 2.78, 2.75, 3.16, 3.22],
    "Malicious Clients": ["None", "9,13,38", "13,42", "32", "5,28", "28,38,40", 
                         "5,9,13,32,33", "33,40", "9,13,38", "28,38,42"],
    "Malicious Count": [0, 3, 2, 1, 2, 3, 5, 2, 3, 3]  # Added count column
}

def generate_minmax_report():
    df = pd.DataFrame(data)

    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='MinMax Attack')
        workbook = writer.book
        ws = writer.sheets['MinMax Attack']

        # ===== FORMATTING =====
        header_fill = PatternFill(start_color="FF0000", end_color="FF0000", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True)
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal='center')

        red_fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE")
        for row in ws.iter_rows(min_row=2, max_row=11, min_col=2, max_col=2):
            if row[0].value <= 10:
                row[0].fill = red_fill

        # Update Norm color scale
        if any(data["Update Norm"][1:]):  # Only if norms exist
            first = FormatObject(type='min')
            last = FormatObject(type='max')
            color_scale = ColorScale(cfvo=[first, last], color=['63BE7B', 'FFEB84', 'F8696B'])
            ws.conditional_formatting.add("C2:C11", Rule(type='colorScale', colorScale=color_scale))

        # Column widths
        for col, width in {'A':8, 'B':12, 'C':12, 'D':20, 'E':12}.items():
            ws.column_dimensions[col].width = width

        # ===== CHARTS =====
        rounds = Reference(ws, min_col=1, min_row=2, max_row=11)

        # 1. Accuracy Chart
        acc_chart = LineChart()
        acc_chart.title = "Accuracy Impact"
        acc_chart.y_axis.title = "Accuracy (%)"
        acc_data = Reference(ws, min_col=2, min_row=1, max_row=11)
        acc_chart.add_data(acc_data, titles_from_data=True)
        acc_chart.set_categories(rounds)
        acc_chart.series[0].graphicalProperties.line.solidFill = "FF0000"
        ws.add_chart(acc_chart, "F2")

        # 2. Norm Chart (only if norms exist)
        if any(data["Update Norm"][1:]):
            norm_chart = BarChart()
            norm_chart.title = "Attack Strength"
            norm_chart.y_axis.title = "Update Norm"
            norm_data = Reference(ws, min_col=3, min_row=1, max_row=11)
            norm_chart.add_data(norm_data, titles_from_data=True)
            norm_chart.set_categories(rounds)
            norm_chart.series[0].graphicalProperties.solidFill = "FF6666"
            ws.add_chart(norm_chart, "F20")

        # 3. Malicious Clients Chart
        mal_chart = BarChart()
        mal_chart.title = "Malicious Clients"
        mal_chart.y_axis.title = "Count"
        mal_data = Reference(ws, min_col=5, min_row=1, max_row=11)  # Using column E
        mal_chart.add_data(mal_data, titles_from_data=True)
        mal_chart.set_categories(rounds)
        mal_chart.series[0].graphicalProperties.solidFill = "990000"
        ws.add_chart(mal_chart, "F38")

    print(f"Report generated: {output_path}")
    print("Note: Your lie attack report remains unchanged")

if __name__ == "__main__":
    generate_minmax_report()