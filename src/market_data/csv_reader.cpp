#include "finance/market_data.hpp"

#include <cerrno>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "finance/error.hpp"

namespace finance {
namespace {

std::string trim(const std::string& text) {
  const auto begin = text.find_first_not_of(" \t\r\n");
  if (begin == std::string::npos) {
    return {};
  }
  const auto end = text.find_last_not_of(" \t\r\n");
  return text.substr(begin, end - begin + 1);
}

std::vector<std::string> split_csv(const std::string& line) {
  std::vector<std::string> fields;
  std::string current;
  bool quoted = false;
  for (const char character : line) {
    if (character == '"') {
      quoted = !quoted;
      continue;
    }
    if (character == ',' && !quoted) {
      fields.push_back(trim(current));
      current.clear();
      continue;
    }
    current.push_back(character);
  }
  fields.push_back(trim(current));
  return fields;
}

Real parse_real(const std::string& text, std::size_t line_number,
                const std::string& column) {
  if (text.empty()) {
    raise(ErrorCode::io_error,
          "empty value for column '" + column + "' on line " +
              std::to_string(line_number));
  }
  errno = 0;
  char* end = nullptr;
  const Real value = std::strtod(text.c_str(), &end);
  if (end == text.c_str() || *end != '\0' || errno == ERANGE) {
    raise(ErrorCode::io_error,
          "invalid number '" + text + "' for column '" + column +
              "' on line " + std::to_string(line_number));
  }
  return value;
}

}  // namespace

std::vector<Real> read_csv_column(const std::string& path,
                                  const std::string& column,
                                  bool has_header) {
  std::ifstream input(path);
  if (!input) {
    raise(ErrorCode::io_error, "cannot open CSV file '" + path + "'");
  }

  if (column.empty()) {
    raise(ErrorCode::invalid_argument, "column name must not be empty");
  }

  std::vector<Real> values;
  std::string line;
  std::size_t line_number = 0;
  std::size_t column_index = 0;
  bool header_seen = false;

  while (std::getline(input, line)) {
    ++line_number;
    const std::string trimmed = trim(line);
    if (trimmed.empty() || trimmed.front() == '#') {
      continue;
    }

    const std::vector<std::string> fields = split_csv(trimmed);

    if (has_header && !header_seen) {
      bool found = false;
      for (std::size_t index = 0; index < fields.size(); ++index) {
        if (fields[index] == column) {
          column_index = index;
          found = true;
          break;
        }
      }
      if (!found) {
        raise(ErrorCode::io_error,
              "column '" + column + "' was not found in '" + path + "'");
      }
      header_seen = true;
      continue;
    }

    if (!has_header && !header_seen) {
      // First data row: resolve the column index from the header-free layout.
      column_index = 0;
      header_seen = true;
    }

    if (column_index >= fields.size()) {
      raise(ErrorCode::io_error,
            "line " + std::to_string(line_number) + " has no column " +
                std::to_string(column_index));
    }
    values.push_back(parse_real(fields[column_index], line_number, column));
  }

  if (values.empty()) {
    raise(ErrorCode::io_error,
          "no numeric values were read from '" + path + "'");
  }
  return values;
}

}  // namespace finance
