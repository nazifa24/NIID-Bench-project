import os
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import PatternFill, Font, Alignment
from openpyxl.chart import LineChart, BarChart, Reference
from openpyxl.formatting.rule import ColorScale, FormatObject, Rule
from openpyxl.chart.marker import Marker

# ===== CONFIGURATION =====
output_path = os.path.join(os.path.expanduser("~"), "Desktop", "combined_attack_results.xlsx")

# Min-max attack data
minmax_data = {
    "Round": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Accuracy (%)": [39.44, 10.00, 10.00, 10.00, 10.00, 10.00, 10.00, 10.00, 10.00, 10.00],
    "Update Norm": [None, 2.19, 2.27, 2.80, 2.41, 2.69, 2.78, 2.75, 3.16, 3.22],
    "Malicious Clients": ["None", "9,13,38", "13,42", "32", "5,28", "28,38,40", 
                         "5,9,13,32,33", "33,40", "9,13,38", "28,38,42"],
    "Malicious Count": [0, 3, 2, 1, 2, 3, 5, 2, 3, 3]  # Added count column
}

# Federated attack data
federated_data = {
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

def create_minmax_sheet(workbook):
    df = pd.DataFrame(minmax_data)
    ws = workbook.create_sheet("MinMax Attack")
    
    # Write data to worksheet
    for r in pd.DataFrame(minmax_data).values.tolist():
        ws.append(r)
    ws.insert_rows(1)  # Add header row
    for col, value in enumerate(minmax_data.keys(), 1):
        ws.cell(row=1, column=col, value=value)
    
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
    if any(minmax_data["Update Norm"][1:]):  # Only if norms exist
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
    if any(minmax_data["Update Norm"][1:]):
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

def create_federated_sheet(workbook):
    df = pd.DataFrame(federated_data)
    ws = workbook.create_sheet("Federated Attack")
    
    # Write data to worksheet
    for r in pd.DataFrame(federated_data).values.tolist():
        ws.append(r)
    ws.insert_rows(1)  # Add header row
    for col, value in enumerate(federated_data.keys(), 1):
        ws.cell(row=1, column=col, value=value)
    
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

def generate_combined_report():
    # Delete existing file if present
    if os.path.exists(output_path):
        try:
            os.remove(output_path)
        except PermissionError:
            print(f"Please close {output_path} if it's open in Excel")
            exit()
    
    # Create new workbook
    workbook = Workbook()
    workbook.remove(workbook.active)  # Remove default sheet
    
    # Create both sheets
    create_minmax_sheet(workbook)
    create_federated_sheet(workbook)
    
    # Save workbook
    workbook.save(output_path)
    print(f"Combined report generated: {output_path}")
    print("Contains both MinMax Attack and Federated Attack reports")

if __name__ == "__main__":
    generate_combined_report()