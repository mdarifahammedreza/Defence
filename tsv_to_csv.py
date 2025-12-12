import csv

def tsv_to_csv(tsv_path, csv_path):
    with open(tsv_path, 'r', newline='', encoding='utf-8') as tsv_file:
        with open(csv_path, 'w', newline='', encoding='utf-8') as csv_file:
            tsv_reader = csv.reader(tsv_file, delimiter='\t')
            csv_writer = csv.writer(csv_file)
            for row in tsv_reader:
                csv_writer.writerow(row)

# Example usage
tsv_to_csv("data/mrna/gdc_sample_sheet.2025-05-13.tsv", "data/mrna/gdc_sample_sheet.2025-05-13.csv")
