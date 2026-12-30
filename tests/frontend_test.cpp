/* Checks the diagnostics of the kernel tool. Lines of the test sources
   that end in "// error: <text>" or "// warning: <text>" must produce a
   message that contains the text. Other lines must not produce any.

   frontend_test <kernel_tool> <its options> <source>... */

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#ifdef _WIN32
#define popen _popen
#define pclose _pclose
#endif

struct Message {
	int line;
	bool is_error;
	std::string text;
	bool matched;
};

static std::vector<Message> expected_messages(const std::string& path)
{
	std::vector<Message> out;
	std::ifstream file(path);
	std::string line;
	for (int number = 1; std::getline(file, line); ++number) {
		for (const std::string mark : { "// error: ", "// warning: " }) {
			const size_t at = line.find(mark);
			if (at != std::string::npos)
				out.push_back({ number, mark == "// error: ", line.substr(at + mark.size()), false });
		}
	}
	return out;
}

/* Runs the tool on a file and returns its messages and exit status. */
static std::vector<Message> reported_messages(const std::string& command, const std::string& path,
                                          int* status)
{
	std::vector<Message> out;
	FILE* pipe = popen((command + " 2>&1").c_str(), "r");
	if (!pipe) {
		*status = -1;
		return out;
	}
	char buffer[4096];
	while (fgets(buffer, sizeof(buffer), pipe)) {
		const std::string line = buffer;
		if (line.find(": note: ") != std::string::npos)
			continue;
		const bool is_error = line.find(": error: ") != std::string::npos;
		int number = 0;
		if (line.compare(0, path.size(), path) == 0)
			sscanf(line.c_str() + path.size(), ":%d:", &number);
		out.push_back({ number, is_error, line, false });
	}
	*status = pclose(pipe);
	return out;
}

int main(int argc, char** argv)
{
	int failures = 0;
	for (int i = 3; i < argc; ++i) {
		const std::string path = argv[i];
		std::vector<Message> expected = expected_messages(path);
		int status = 0;
		std::vector<Message> reported = reported_messages(std::string("\"") + argv[1] +
			"\" \"" + path + "\" " + argv[2] + " --check", path, &status);
		for (Message& e : expected) {
			for (Message& r : reported) {
				if (r.line == e.line && r.is_error == e.is_error && r.text.find(e.text) != std::string::npos)
					e.matched = r.matched = true;
			}
			if (!e.matched) {
				fprintf(stderr, "FAIL: %s:%d: no message with '%s'\n",
					path.c_str(), e.line, e.text.c_str());
				failures++;
			}
		}
		for (const Message& r : reported) {
			if (!r.matched) {
				fprintf(stderr, "FAIL: unexpected: %s", r.text.c_str());
				failures++;
			}
		}
		const bool refused = std::any_of(expected.begin(), expected.end(),
			[](const Message& e) { return e.is_error; });
		if ((status != 0) != refused) {
			fprintf(stderr, "FAIL: %s: exit status %d\n", path.c_str(), status);
			failures++;
		}
	}
	if (failures)
		return 1;
	printf("ok\n");
	return 0;
}
