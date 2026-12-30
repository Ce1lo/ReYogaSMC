# SPDX-License-Identifier: GPL-2.0-only
"""Host tests for Gen 7+ Custom Mode (0xFF) extended CPU/GPU limit contracts."""

import pathlib
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]

HARNESS = r"""
#include "LegionCustomLimits.hpp"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>

static void put_le32(uint8_t *dst, uint32_t v) {
    dst[0] = uint8_t(v & 0xFF);
    dst[1] = uint8_t((v >> 8) & 0xFF);
    dst[2] = uint8_t((v >> 16) & 0xFF);
    dst[3] = uint8_t((v >> 24) & 0xFF);
}

int main() {
    using namespace LegionCustomLimits;
    uint32_t out[5] = {};
    bool hasDefault = false;

    // 1. 5-byte CGTB (CPUTempLimit): cur=92, default=90, step=1, min=85, max=100
    const uint8_t cgtb[5] = {92, 90, 1, 85, 100};
    assert(parseBuffer(cgtb, sizeof(cgtb), out, &hasDefault));
    assert(hasDefault);
    assert(out[0] == 92 && out[1] == 1 && out[2] == 85 && out[3] == 100 && out[4] == 90);

    // 2. 5-byte GGTB (GPUTempLimit): cur=85, default=87, step=1, min=76, max=87
    const uint8_t ggtb[5] = {85, 87, 1, 76, 87};
    assert(parseBuffer(ggtb, sizeof(ggtb), out, &hasDefault));
    assert(hasDefault);
    assert(out[0] == 85 && out[1] == 1 && out[2] == 76 && out[3] == 87 && out[4] == 87);

    // 3. Reject 5-byte default > max (default=200, max=100)
    const uint8_t bad_def5[5] = {90, 200, 1, 85, 100};
    assert(!parseBuffer(bad_def5, sizeof(bad_def5), out, &hasDefault));

    // 4. 16-byte DTGG (GPUPPABPower): cur=15, step=5, min=0, max=15
    uint8_t dtgg[16] = {};
    put_le32(dtgg + 0, 15);
    put_le32(dtgg + 4, 5);
    put_le32(dtgg + 8, 0);
    put_le32(dtgg + 12, 15);
    assert(parseBuffer(dtgg, sizeof(dtgg), out, &hasDefault));
    assert(!hasDefault);
    assert(out[0] == 15 && out[1] == 5 && out[2] == 0 && out[3] == 15 && out[4] == 0);

    // 5. 20-byte Gen 7 GCC3 (CPUPeakPower): cur=90, default=65, step=1, min=35, max=95
    uint8_t gcc3[20] = {};
    put_le32(gcc3 + 0, 90);
    put_le32(gcc3 + 4, 65);
    put_le32(gcc3 + 8, 1);
    put_le32(gcc3 + 12, 35);
    put_le32(gcc3 + 16, 95);
    assert(parseBuffer(gcc3, sizeof(gcc3), out, &hasDefault));
    assert(hasDefault);
    assert(out[0] == 90 && out[1] == 1 && out[2] == 35 && out[3] == 95 && out[4] == 65);

    // 6. Reject 18-byte trailing-junk buffer
    uint8_t junk18[18] = {};
    memcpy(junk18, dtgg, 16);
    junk18[16] = 0xDE;
    junk18[17] = 0xAD;
    assert(!parseBuffer(junk18, sizeof(junk18), out, &hasDefault));

    // 7. Reject 20-byte default > max (default=200, max=100)
    uint8_t bad_def20[20] = {};
    put_le32(bad_def20 + 0, 90);
    put_le32(bad_def20 + 4, 200);
    put_le32(bad_def20 + 8, 1);
    put_le32(bad_def20 + 12, 85);
    put_le32(bad_def20 + 16, 100);
    assert(!parseBuffer(bad_def20, sizeof(bad_def20), out, &hasDefault));

    // 7b. Reject unverified legacy 20-byte layout {cur, step, min, max, default}
    uint8_t legacy20[20] = {};
    put_le32(legacy20 + 0, 90);
    put_le32(legacy20 + 4, 1);
    put_le32(legacy20 + 8, 35);
    put_le32(legacy20 + 12, 95);
    put_le32(legacy20 + 16, 65);
    assert(!parseBuffer(legacy20, sizeof(legacy20), out, &hasDefault));

    // 8. Reject step == 0, min >= max, unaligned range
    uint8_t bad_step[16] = {};
    put_le32(bad_step + 0, 50);
    put_le32(bad_step + 4, 0);
    put_le32(bad_step + 8, 10);
    put_le32(bad_step + 12, 90);
    assert(!parseBuffer(bad_step, sizeof(bad_step), out, &hasDefault));

    // 9. Target validation respects step/min/max
    uint32_t gpu_range[5] = {15, 5, 0, 15, 0};
    assert(isValidWriteTarget(gpu_range, 0));
    assert(isValidWriteTarget(gpu_range, 10));
    assert(isValidWriteTarget(gpu_range, 15));
    assert(!isValidWriteTarget(gpu_range, 12));
    assert(!isValidWriteTarget(gpu_range, 20));

    // 10. Model/BIOS write gate allows verified 82RD + JUCN, and PCI-matched spoofed Hackintosh SMBIOS
    assert(isWriteAllowedForIdentity("82RD", "JUCN"));
    assert(isWriteAllowedForIdentity("", "", "legion5-gen7-arh", "pci_matched"));
    assert(isWriteAllowedForIdentity(nullptr, nullptr, "legion5-gen7-arh", "pci_matched"));
    assert(!isWriteAllowedForIdentity("", "", "legion5-gen7-arh", "unmatched"));
    assert(!isWriteAllowedForIdentity("", "", "legion7-16achg6-gkcn", "pci_matched"));
    assert(!isWriteAllowedForIdentity("82RE", "JUCN", "legion5-gen7-arh", "pci_matched"));
    assert(!isWriteAllowedForIdentity("82RD", "K9CN", "legion5-gen7-arh", "pci_matched"));
    assert(!isWriteAllowedForIdentity("82N6", "GKCN", "legion5-gen7-arh", "pci_matched"));
    assert(!isWriteAllowedForIdentity("", ""));
    assert(!isWriteAllowedForIdentity(nullptr, nullptr));

    // 11. Shared descriptor table integrity (7 unique keys, matching get/set pairs)
    for (unsigned i = 0; i < kCount; ++i) {
        assert(kDescriptors[i].key && kDescriptors[i].key[0] != '\0');
        assert(kDescriptors[i].setMethod == kDescriptors[i].getMethod + 1);
        for (unsigned j = i + 1; j < kCount; ++j)
            assert(strcmp(kDescriptors[i].key, kDescriptors[j].key) != 0);
    }

    puts("PASS");
    return 0;
}
"""


class LegionCustomLimitsTests(unittest.TestCase):
    def test_header_parser_descriptors_and_write_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp) / "test_limits.cpp"
            exe = pathlib.Path(tmp) / "test_limits"
            src.write_text(HARNESS, encoding="utf-8")
            subprocess.run(
                [
                    "clang++",
                    "-std=c++17",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{ROOT / 'ReYogaSMC/Platform'}",
                    str(src),
                    "-o",
                    str(exe),
                ],
                check=True,
            )
            out = subprocess.check_output([str(exe)], text=True)
            self.assertEqual(out.strip(), "PASS")

    def test_no_duplicate_custom_mode_symbols(self):
        vpc_controls = (ROOT / "ReYogaSMC/Platform/IdeaVPCControls.cpp").read_text(encoding="utf-8")
        vpc_telemetry = (ROOT / "ReYogaSMC/Platform/IdeaVPCTelemetry.cpp").read_text(encoding="utf-8")
        for text in (vpc_controls, vpc_telemetry):
            self.assertNotIn("CustomModeSupported", text)
            self.assertNotIn("SMARTFAN_MODE_CUSTOM", text)
            self.assertIn("kGameZoneThermalModeCustom", text)
            self.assertIn("LegionCustomLimits::kDescriptors", text)
        self.assertIn("wmig->setFanTable(", vpc_controls)
        self.assertIn("wmig->getFanTable(", vpc_telemetry)

    def test_restore_power_limits_keeps_legacy_and_restores_custom(self):
        controls = (ROOT / "ReYogaSMC/Platform/IdeaVPCControls.cpp").read_text(encoding="utf-8")
        self.assertIn("if (!restorePowerLimits())", controls)
        self.assertIn("if (customLimitsSaved)", controls)
        self.assertIn("originalCustomLimits[i]", controls)
        self.assertIn("isCustomLimitWriteVerified()", controls)


if __name__ == "__main__":
    unittest.main()
