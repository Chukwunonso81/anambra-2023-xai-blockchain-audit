// scripts/deploy_and_benchmark.js
const hre = require("hardhat");
const fs = require("fs");
const crypto = require("crypto");

async function main() {
  const Ledger = await hre.ethers.getContractFactory("AnambraElectoralXAILedger");
  const ledger = await Ledger.deploy();
  await ledger.waitForDeployment();
  console.log("Deployed AnambraElectoralXAILedger to:", await ledger.getAddress());

  const rows = fs.readFileSync("data/anambra_2023_pu_synthetic_v2.csv", "utf8")
    .trim().split("\n").slice(1, 501);

  const gasUsed = [];
  const latencies = [];
  let firstPuHash = null;
  let firstDigest = null;

  for (let i = 0; i < rows.length; i++) {
    const cols = rows[i].split(",");
    const puId = cols[0];
    const lgaId = parseInt(cols[1], 10);
    const isAnom = parseInt(cols[14], 10);

    const puIdHash = "0x" + crypto.createHash("sha256").update(puId).digest("hex");
    const canonical = JSON.stringify({ puId, lgaId, raw: cols.slice(2, 14) });
    const recordHash = "0x" + crypto.createHash("sha256").update(canonical + `NONCE-${lgaId}`).digest("hex");
    const scoreBps = isAnom === 1 ? 8200 : 1400;
    const reasonCode = isAnom === 1 ? hre.ethers.encodeBytes32String("RC01").slice(0, 10) : "0x00000000";

    const t0 = performance.now();
    const tx = await ledger.recordTallyCommitment(puIdHash, lgaId, recordHash, scoreBps, reasonCode);
    const receipt = await tx.wait();
    latencies.push(performance.now() - t0);
    gasUsed.push(Number(receipt.gasUsed));

    if (i === 0) {
      firstPuHash = puIdHash;
      firstDigest = recordHash;
    }
  }

  const tampered = "0x" + (BigInt(firstDigest) ^ 1n).toString(16).padStart(64, "0");
  const [okOrig] = await ledger.verifyRecordIntegrity(firstPuHash, firstDigest);
  const [okTamp] = await ledger.verifyRecordIntegrity(firstPuHash, tampered);
  console.log(`Single-bit tamper check -> Valid: ${okOrig}, Tampered: ${okTamp}`);

  const meanGas = gasUsed.reduce((a, b) => a + b, 0) / gasUsed.length;
  const meanLat = latencies.reduce((a, b) => a + b, 0) / latencies.length;
  console.log(`Mean Gas: ${meanGas.toFixed(0)} | Mean Local Hardhat Latency: ${meanLat.toFixed(2)} ms`);
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
