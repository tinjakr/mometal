// Release-binary option table: compiles out all TestHook options (NORTH_STAR.md 4.11).
// Linked directly into `mometal` ahead of libmometal_host.a so TestHook symbols/strings never ship.
#define MOMETAL_RELEASE_NO_TEST_HOOKS 1
#include "../core/options.cpp"
