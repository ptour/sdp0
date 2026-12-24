#pragma once

#include <sys/wait.h>

#include <cstdlib>
#include <initializer_list>
#include <string>

inline int run_verifier(const std::string& executable,
                        std::initializer_list<std::string> arguments) {
  // Quote paths and arguments as single shell words, including embedded apostrophes.
  std::string command;
  const auto append_word = [&](const std::string& word) {
    command += '\'';
    for (char c : word) {
      if (c == '\'') {
        command += "'\\''";
      } else {
        command += c;
      }
    }
    command += "' ";
  };
  append_word(executable);
  for (const auto& argument : arguments) {
    append_word(argument);
  }
  command += ">/dev/null";
  const int status = std::system(command.c_str());
  return status != -1 && WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}
