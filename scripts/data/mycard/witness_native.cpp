/* Immutable, C-only readers for the ADR 0013 conditional-public witness.
 *
 * The witness process installs these before creating any duel, so a Lua condition that forces
 * `read_script` / `read_card` never re-enters Python. The script and card tables are filled
 * before `pw_native_freeze()` and are read-only afterwards; the callbacks themselves are plain
 * C functions in this shared object, not ctypes trampolines.
 *
 * Build (see scripts/data/mycard/public_witness.py):
 *   g++ -O2 -fPIC -std=c++17 -shared -I<core copy> witness_native.cpp -o libwitness_native.so
 *
 * Symbols:
 *   pw_native_add_script(name, data, len)       copy one script (basename keyed)
 *   pw_native_add_card(code, alias, setcode, type, atk, def, level, race, attribute)
 *   pw_native_freeze()                          reject later table writes
 *   pw_native_install(set_sr, set_cr, set_mh, handler)
 *   pw_native_script_reader_addr() / pw_native_card_reader_addr()
 *   pw_native_script_calls() / pw_native_missing_scripts()
 *   pw_native_card_calls() / pw_native_missing_cards()
 *   pw_native_frozen()
 */
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "card_data.h"

namespace {

std::map<std::string, std::vector<uint8_t>> g_scripts;
std::map<uint32_t, card_data> g_cards;
bool g_frozen = false;
long g_script_calls = 0;
long g_missing_scripts = 0;
long g_card_calls = 0;
long g_missing_cards = 0;

std::string basename_of(const char* name) {
	std::string s(name ? name : "");
	const auto slash = s.find_last_of("/\\");
	return slash == std::string::npos ? s : s.substr(slash + 1);
}

uint8_t* pw_script_reader(const char* name, int* len) {
	++g_script_calls;
	if(!name || !len) {
		++g_missing_scripts;
		if(len)
			*len = 0;
		return nullptr;
	}
	auto it = g_scripts.find(basename_of(name));
	if(it == g_scripts.end()) {
		++g_missing_scripts;
		*len = 0;
		return nullptr;
	}
	*len = static_cast<int>(it->second.size());
	return it->second.data();
}

uint32_t pw_card_reader(uint32_t code, card_data* data) {
	++g_card_calls;
	auto it = g_cards.find(code);
	if(it == g_cards.end()) {
		++g_missing_cards;
		if(data)
			data->clear();
		return 0;
	}
	if(data)
		*data = it->second;
	return 0;
}

typedef void (*set_script_reader_t)(uint8_t* (*)(const char*, int*));
typedef void (*set_card_reader_t)(uint32_t (*)(uint32_t, card_data*));
typedef void (*set_message_handler_t)(uint32_t (*)(intptr_t, uint32_t));

}  // namespace

extern "C" {

int pw_native_add_script(const char* name, const uint8_t* data, int32_t len) {
	if(g_frozen || !name || !data || len < 0)
		return -1;
	g_scripts[basename_of(name)] = std::vector<uint8_t>(data, data + len);
	return 0;
}

int pw_native_add_card(uint32_t code, uint32_t alias, uint64_t setcode, uint32_t type, int32_t atk,
                       int32_t def, uint32_t level, uint32_t race, uint32_t attribute) {
	if(g_frozen || code == 0)
		return -1;
	card_data d;
	d.code = code;
	d.alias = alias;
	write_setcode(d.setcode, setcode);
	d.type = type;
	d.attack = atk;
	if(type & TYPE_LINK) {
		d.defense = 0;
		d.link_marker = static_cast<uint32_t>(def);
	} else {
		d.defense = def;
		d.link_marker = 0;
	}
	d.level = level & 0xffu;
	d.lscale = (level >> 24) & 0xffu;
	d.rscale = (level >> 16) & 0xffu;
	d.race = race;
	d.attribute = attribute;
	g_cards[code] = d;
	return 0;
}

int pw_native_freeze() {
	g_frozen = true;
	return 0;
}

int pw_native_frozen() {
	return g_frozen ? 1 : 0;
}

void pw_native_install(void* set_sr, void* set_cr, void* set_mh, void* handler) {
	if(set_sr)
		reinterpret_cast<set_script_reader_t>(set_sr)(pw_script_reader);
	if(set_cr)
		reinterpret_cast<set_card_reader_t>(set_cr)(pw_card_reader);
	if(set_mh && handler)
		reinterpret_cast<set_message_handler_t>(set_mh)(
			reinterpret_cast<uint32_t (*)(intptr_t, uint32_t)>(handler));
}

void* pw_native_script_reader_addr() {
	return reinterpret_cast<void*>(pw_script_reader);
}

void* pw_native_card_reader_addr() {
	return reinterpret_cast<void*>(pw_card_reader);
}

long pw_native_script_calls() {
	return g_script_calls;
}

long pw_native_missing_scripts() {
	return g_missing_scripts;
}

long pw_native_card_calls() {
	return g_card_calls;
}

/* Test-only inspection of the served card row (the harness asserts the C reader serves the same
 * bytes as the Python reader). */
int32_t pw_native_card_attack(uint32_t code) {
	auto it = g_cards.find(code);
	return it == g_cards.end() ? -1 : it->second.attack;
}

int32_t pw_native_card_defense(uint32_t code) {
	auto it = g_cards.find(code);
	return it == g_cards.end() ? -1 : it->second.defense;
}

long pw_native_missing_cards() {
	return g_missing_cards;
}

}  // extern "C"
