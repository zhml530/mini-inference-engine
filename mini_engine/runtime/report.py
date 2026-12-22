"""Plain-text table printing for execution and memory plans."""


def print_table(headers, rows, numeric_columns=()):
    rows = [[str(value) for value in row] for row in rows]
    widths = [max([len(header)] + [len(row[i]) for row in rows])
              for i, header in enumerate(headers)]

    def format_row(row):
        return " | ".join(value.rjust(width) if i in numeric_columns else value.ljust(width)
                          for i, (value, width) in enumerate(zip(row, widths)))

    print(format_row(headers))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(format_row(row))
