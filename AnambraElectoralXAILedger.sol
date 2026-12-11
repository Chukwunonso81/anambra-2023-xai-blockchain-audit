// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

contract AnambraElectoralXAILedger {
    address public admin;
    mapping(address => bool) public authorizedGateways;

    enum AuditStatus { VERIFIED, QUARANTINED_FOR_AUDIT, CLEARED_AFTER_REVIEW }

    struct TallyCommitment {
        bytes32 recordHash;
        uint16 lgaId;
        uint16 aiRiskScoreBps;
        bytes4 shapReasonCode;
        uint64 committedAt;
        AuditStatus status;
        bool exists;
    }

    mapping(bytes32 => TallyCommitment) private commitments;
    uint256 public totalCommitted;
    uint256 public totalQuarantined;

    event TallyAnchored(
        bytes32 indexed puIdHash,
        uint16 indexed lgaId,
        bytes32 recordHash,
        uint16 aiRiskScoreBps,
        bytes4 shapReasonCode,
        AuditStatus status
    );

    modifier onlyGateway() {
        require(authorizedGateways[msg.sender], "Unauthorized gateway");
        _;
    }

    constructor() {
        admin = msg.sender;
        authorizedGateways[msg.sender] = true;
    }

    function recordTallyCommitment(
        bytes32 puIdHash,
        uint16 lgaId,
        bytes32 recordHash,
        uint16 aiRiskScoreBps,
        bytes4 shapReasonCode
    ) external onlyGateway {
        require(!commitments[puIdHash].exists, "Replay rejected: PU already anchored");
        require(aiRiskScoreBps <= 10000, "Invalid score");

        AuditStatus status = (aiRiskScoreBps >= 6500)
            ? AuditStatus.QUARANTINED_FOR_AUDIT
            : AuditStatus.VERIFIED;

        commitments[puIdHash] = TallyCommitment({
            recordHash: recordHash,
            lgaId: lgaId,
            aiRiskScoreBps: aiRiskScoreBps,
            shapReasonCode: shapReasonCode,
            committedAt: uint64(block.timestamp),
            status: status,
            exists: true
        });

        totalCommitted += 1;
        if (status == AuditStatus.QUARANTINED_FOR_AUDIT) {
            totalQuarantined += 1;
        }

        emit TallyAnchored(puIdHash, lgaId, recordHash, aiRiskScoreBps, shapReasonCode, status);
    }

    function verifyRecordIntegrity(bytes32 puIdHash, bytes32 recomputedHash)
        external view returns (bool isAuthentic, AuditStatus status, uint16 riskScoreBps, bytes4 reasonCode)
    {
        require(commitments[puIdHash].exists, "Record not found");
        TallyCommitment memory c = commitments[puIdHash];
        return (c.recordHash == recomputedHash, c.status, c.aiRiskScoreBps, c.shapReasonCode);
    }
}
