#include "emit.h"

namespace husk { namespace frontend {

/* One line per kernel, followed by one per argument. The type is last
   because it may contain spaces.

     kernel <name>
     buffer <name> <element size> <element align> <element type>
     value <name> <size> <align> <type>
*/
std::string kernel_args(const Program& program)
{
	std::string out = "/* husk kernel arguments\n";
	for (const Entry& entry : program.entries) {
		if (!entry.defined)
			continue;
		out += "kernel " + entry.name + "\n";
		for (const Parameter& p : entry.parameters)
			out += (p.is_buffer ? "buffer " : "value ") + p.name + " " +
				std::to_string(p.size) + " " + std::to_string(p.align) + " " + p.type + "\n";
	}
	return out + "*/\n";
}

} } /* namespace husk::frontend */
