import os
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import PatternFill, Font, Alignment
from openpyxl.chart import LineChart, BarChart, Reference
from openpyxl.formatting.rule import ColorScale, FormatObject, Rule
from openpyxl.chart.marker import Marker

# Set output path to Desktop to avoid permission issues
output_path = os.path.join(os.path.expanduser("~"), "Desktop", "federated_attack_results.xlsx")

# Your exact data from logs (Rounds 1-50)
data = {
    "Round": list(range(1, 51)),
    "Accuracy (%)": [
        34.33, 41.28, 34.83, 35.12, 28.31, 25.47, 10.61, 14.76, 16.03, 10.00,
        *[10.00]*40  # Rounds 11-50 at 10%
    ],
    "Update Norm": [
        None, None, 2.28, 2.82, None, 2.79, 3.01, 3.08, 3.22, 3.22,
        3.80, 3.20, 3.55, 3.59, 3.56, 3.62, 3.82, 3.93, 3.79, 3.67,
        3.90, 3.97, 4.00, 4.13, 4.41, 4.35, 4.50, 4.27, 4.41, 4.50,
        4.62, 4.44, 4.62, 4.62, 4.53, 4.66, 4.70, 4.63, None, 4.83,
        4.85, 4.98, 4.80, 4.98, 4.84, 4.86, 4.92, 4.94, 5.17, 4.94
    ],
    "Malicious Clients": [
        "None", "None", "13,42", "32", "None", "28,38", "9", "33", "13,38", "28,42",
        "38", "32,33,42", "5,25,28,42", "25", "38", "28,38", "25,33", "32,42", 
        "9,38,40,42", "28", "40,42", "5,38", "9,28", "13,28", "13,38", "9", "9",
        "38,40", "32,33,38,40", "5,40", "9,33,40", "13,25,33,38", "9,25,33", 
        "9,25,28", "9", "5,13,33,38,42", "5,40,42", "5,32,38,42", "None", 
        "9,32,33", "33", "38", "33,40,42", "13", "33,38,40", "13,25,38", 
        "5,33,40", "13,33,42", "13", "5"
    ],
    "Attack Active?": ["No"]*2 + ["Yes"]*48  # Rounds 3-50 are attacks
}

# Create DataFrame
df = pd.DataFrame(data)

# Delete existing file if present
if os.path.exists(output_path):
    try:
        os.remove(output_path)
    except PermissionError:
        print(f"Please close {output_path} if it's open in Excel")
        exit()

# Save to Excel
with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
    df.to_excel(writer, index=False, sheet_name='Attack Results')
    
    # Get workbook and worksheet
    workbook = writer.book
    ws = writer.sheets['Attack Results']
    
    # ===== FORMATTING =====
    # 1. Header formatting
    header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True)
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal='center')
    
    # 2. Conditional formatting
    # Accuracy ≤10% = red fill
    red_fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE")
    for row in ws.iter_rows(min_row=2, max_row=51, min_col=2, max_col=2):
        if row[0].value is not None and row[0].value <= 10:
            row[0].fill = red_fill
    
    # Update Norm color scale
    first = FormatObject(type='min')
    last = FormatObject(type='max')
    colors = ['63BE7B', 'FFEB84', 'F8696B']  # Green-Yellow-Red
    color_scale = ColorScale(cfvo=[first, last], color=colors)
    rule = Rule(type='colorScale', colorScale=color_scale)
    ws.conditional_formatting.add("C2:C51", rule)
    
    # 3. Column widths
    col_widths = {'A': 8, 'B': 12, 'C': 12, 'D': 20, 'E': 12}
    for col, width in col_widths.items():
        ws.column_dimensions[col].width = width
    
    # ===== CHARTS =====
    # Data references
    rounds = Reference(ws, min_col=1, min_row=2, max_row=51)
    
    # 1. Accuracy Trend Line Chart
    acc_chart = LineChart()
    acc_chart.title = "Model Accuracy Over Rounds"
    acc_chart.y_axis.title = "Accuracy (%)"
    acc_chart.x_axis.title = "Round"
    acc_chart.height = 8
    acc_chart.width = 16
    
    acc_data = Reference(ws, min_col=2, min_row=1, max_row=51)
    acc_chart.add_data(acc_data, titles_from_data=True)
    acc_chart.set_categories(rounds)
    
    # Customize line style
    acc_chart.series[0].graphicalProperties.line.width = 25000  # 2.5pt width
    acc_chart.series[0].graphicalProperties.line.solidFill = "4472C4"
    
    ws.add_chart(acc_chart, "F2")
    
    # 2. Attack Norm Bar Chart
    norm_chart = BarChart()
    norm_chart.title = "Attack Norm Severity"
    norm_chart.y_axis.title = "Norm Value"
    norm_chart.height = 8
    norm_chart.width = 16
    
    norm_data = Reference(ws, min_col=3, min_row=1, max_row=51)
    norm_chart.add_data(norm_data, titles_from_data=True)
    norm_chart.set_categories(rounds)
    
    # Customize bar color
    norm_chart.series[0].graphicalProperties.solidFill = "F8696B"  # Red
    
    ws.add_chart(norm_chart, "F20")
    
    # 3. Combined Chart (Fixed with proper markers)
    combo_chart = LineChart()
    combo_chart.title = "Accuracy vs Attack Norms"
    combo_chart.y_axis.title = "Value"
    combo_chart.height = 10
    combo_chart.width = 20
    
    combo_data = Reference(ws, min_col=2, max_col=3, min_row=1, max_row=51)
    combo_chart.add_data(combo_data, titles_from_data=True)
    combo_chart.set_categories(rounds)
    
    # Configure series styles
    # Series 0 (Accuracy) - Blue line
    combo_chart.series[0].graphicalProperties.line.solidFill = "4472C4"
    combo_chart.series[0].graphicalProperties.line.width = 25000
    
    # Series 1 (Attack Norm) - Red markers only
    combo_chart.series[1].graphicalProperties.line.noFill = True
    norm_marker = Marker('diamond', size=8)
    combo_chart.series[1].marker = norm_marker
    combo_chart.series[1].marker.graphicalProperties.solidFill = "FF0000"
    
    ws.add_chart(combo_chart, "F38")

print(f"Professional report generated at:\n{output_path}")
print("Charts included: Accuracy Trend, Attack Norms, Combined View")