# Inspecting a protected card

For cards that belong to somebody else and must not be copied or sent anywhere. Start from the profile
`config/cards/protected_card.yaml`: cloud and connection list are locked, and the power-up test refuses to run while a value is missing.

## Ask the card's owner
1. The card's full name and part number.
2. Supply voltages, normal current, maximum current, and the connector pins.
3. May the card be powered on its own? Which inputs must be connected?
4. One known-good card, even for a single day. **This matters most:** the visual and the heat test both compare with it.
5. Any cards with known faults, and the repair records.
6. Written permission to photograph the card, and where the pictures may be stored.

## Safe demonstration
- Start with the simulator, then an ordinary card you own, then the protected card.
- Use an ESD wrist strap and mat. Handle the card only as its owner allows.
- Keep `cloud.enabled: false`, `allow_cloud: false` and `allow_copy: false` until permission is in writing.
- Say clearly that the heat test finds suspicious parts. A technician confirms the fault.
- Keep such profiles out of a public repository: files named `config/cards/private_*.yaml` are ignored by Git.
