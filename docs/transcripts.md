# Agent Demo Transcripts

Generated live by `demo/run_demos.py` against `create_agent` + `qwen3:4b-instruct-2507-q4_K_M` (Ollama, local), Kev reranker off. Tool results are the exact JSON the model received.

## Demo 1: Ambiguous Search -> Clarification -> Selection

### Turn 1
**User:** I need a Cable Gland PG16
- *Tool call:* `search_products({'query': 'Cable Gland PG16'})`
- *Tool result (`search_products`):* `{"status": "needs_clarification", "query": "Cable Gland PG16", "question": "Multiple matching products were found. Which one would you like? Reply with the option number or product ID:", "choices": [{"option": 1, "id": "P-0017", "code": "CBL-GLD-PG16", "name": "Cable Gland PG16", "category": "Cables & Wiring", "price": 1.3, "currency": "MYR", "uom": "PCS", "stock": 700, "confidence": 1.0, "description": "Nylon cable gland, PG16 thread, IP68 when correctly torqued."}, {"option": 2, "id": "P-0018", "code": "CBL-GLD-PG16-BR", "name": "Cable Gland PG16", "category": "Cables & Wiring", "price": 1.55, "currency": "MYR", "uom": "PCS", "stock": 350, "confidence": 1.0, "description": "Brass cable gland, PG16 thread, nickel plated, IP68."}, {"option": 3, "id": "P-0020", "code": "CBL-TRK-25X16", "name": "Cable Trunking 25 x 16mm", "category": "Cables & Wiring", "price": 4.5, "currency": "MYR", "uom": "MTR", "stock": 340, "confidence": 0.6626, "description": "Self-adhesive PVC cable trunking with clip-on lid, 2 metre length."}, {"option": 4, "id": "P-0015", "code": "CBL-CAT6-305", "name": "Cat6 Network Cable 305m Box", "category": "Cables & Wiring", "price": 420.0, "currency": "MYR", "uom": "BOX", "stock": 24, "confidence": 0.4666, "description": "UTP Cat6 solid copper network cable, 305 metre pull box."}, {"option": 5, "id": "P-0016", "code": "CBL-COAX-RG6", "name": "Coaxial Cable RG6", "category": "Cables & Wiring", "price": 2.2, "currency": "MYR", "uom": "MTR", "stock": 900, "confidence": 0.4626, "description": "75 ohm coaxial cable with foil and braid screen for satellite runs."}]}`

**Agent (5.95s):**
Multiple matching products were found. Which one would you like? Reply with the option number or product ID:  
1. Cable Gland PG16 (ID: P-0017) - Nylon, IP68, stock: 700, price: 1.3 MYR/PCS  
2. Cable Gland PG16 (ID: P-0018) - Brass, nickel plated, IP68, stock: 350, price: 1.55 MYR/PCS  
3. Cable Trunking 25 x 16mm (ID: P-0020) - PVC, 2m, stock: 340, price: 4.5 MYR/MTR  
4. Cat6 Network Cable 305m Box (ID: P-0015) - Solid copper, 305m, stock: 24, price: 420.0 MYR/BOX  
5. Coaxial Cable RG6 (ID: P-0016) - 75 ohm, stock: 900, price: 2.2 MYR/MTR  

Please reply with the option number or product ID.

### Turn 2
**User:** 2
- *Tool call:* `get_product_details({'product_id': 'P-0018'})`
- *Tool result (`get_product_details`):* `{"status": "ok", "product": {"id": "P-0018", "code": "CBL-GLD-PG16-BR", "name": "Cable Gland PG16", "category": "Cables & Wiring", "price": 1.55, "currency": "MYR", "uom": "PCS", "stock": 350, "description": "Brass cable gland, PG16 thread, nickel plated, IP68."}}`

**Agent (3.53s):**
Product Details:  
- ID: P-0018  
- Name: Cable Gland PG16  
- Category: Cables & Wiring  
- Price: 1.55 MYR/PCS  
- Stock: 350 PCS  
- Description: Brass cable gland, PG16 thread, nickel plated, IP68  

Would you like to add this to your shortlist? If so, how many would you like?

**Final State Snapshot:**
- `selected_product`: `P-0018`
- `seen_product_ids`: `['P-0017', 'P-0018', 'P-0020', 'P-0015', 'P-0016']`
- `shortlist`: `[]`

## Demo 2: State Across Turns (Shortlist Merge & Running Total)

### Turn 1
**User:** Find FST-HB-M12X50 and add 3 to my shortlist
- *Tool call:* `search_products({'query': 'FST-HB-M12X50'})`
- *Tool result (`search_products`):* `{"status": "selected", "query": "FST-HB-M12X50", "selected_product": {"id": "P-0001", "code": "FST-HB-M12X50", "name": "Hex Bolt M12 x 50mm", "category": "Fasteners", "price": 1.85, "currency": "MYR", "uom": "PCS", "stock": 420, "confidence": 1.0, "description": "Grade 8.8 zinc-plated hexagon head bolt, coarse thread, 50mm shank."}, "confidence": 1.0, "results": [{"id": "P-0001", "code": "FST-HB-M12X50", "name": "Hex Bolt M12 x 50mm", "category": "Fasteners", "price": 1.85, "currency": "MYR", "uom": "PCS", "stock": 420, "confidence": 1.0, "description": "Grade 8.8 zinc-plated hexagon head bolt, coarse thread, 50mm shank."}], "message": "High-confidence match selected: Hex Bolt M12 x 50mm (ID: P-0001, code: FST-HB-M12X50, confidence: 1.00)."}`
- *Tool call:* `add_to_shortlist({'product_id': 'P-0001', 'quantity': 3})`
- *Tool result (`add_to_shortlist`):* `{"status": "ok", "action": "added", "item": {"id": "P-0001", "code": "FST-HB-M12X50", "name": "Hex Bolt M12 x 50mm", "category": "Fasteners", "price": 1.85, "currency": "MYR", "uom": "PCS", "stock": 420, "quantity": 3}, "message": "Added 3 x Hex Bolt M12 x 50mm (P-0001)."}`

**Agent (2.26s):**
3 x Hex Bolt M12 x 50mm (P-0001) has been added to your shortlist.

### Turn 2
**User:** Search for steel toe boots size 7
- *Tool call:* `search_products({'query': 'steel toe boots size 7'})`
- *Tool result (`search_products`):* `{"status": "selected", "query": "steel toe boots size 7", "selected_product": {"id": "P-0053", "code": "SFT-BOT-S7", "name": "Safety Boots Size 7", "category": "Safety Equipment", "price": null, "currency": "MYR", "uom": "PRS", "stock": 75, "confidence": 0.8393, "description": "Steel toe cap safety boots, size 7. Price under review with supplier.", "caveats": ["price on request (price under review)"]}, "confidence": 0.8393, "results": [{"id": "P-0053", "code": "SFT-BOT-S7", "name": "Safety Boots Size 7", "category": "Safety Equipment", "price": null, "currency": "MYR", "uom": "PRS", "stock": 75, "confidence": 0.8393, "description": "Steel toe cap safety boots, size 7. Price under review with supplier.", "caveats": ["price on request (price under review)"]}], "message": "High-confidence match selected: Safety Boots Size 7 (ID: P-0053, code: SFT-BOT-S7, confidence: 0.84)."}`

**Agent (1.23s):**
Safety Boots Size 7 (P-0053) is available with 75 in stock. Price is on request (under review with supplier).

### Turn 3
**User:** Add 2 more of P-0001 and 1 of P-0053 to my shortlist
- *Tool call:* `add_to_shortlist({'product_id': 'P-0001', 'quantity': 2, 'replace': False})`
- *Tool result (`add_to_shortlist`):* `{"status": "ok", "action": "added", "item": {"id": "P-0001", "code": "FST-HB-M12X50", "name": "Hex Bolt M12 x 50mm", "category": "Fasteners", "price": 1.85, "currency": "MYR", "uom": "PCS", "stock": 420, "quantity": 2}, "message": "Added 2 x Hex Bolt M12 x 50mm (P-0001)."}`
- *Tool call:* `add_to_shortlist({'product_id': 'P-0053', 'quantity': 1, 'replace': False})`
- *Tool result (`add_to_shortlist`):* `{"status": "ok", "action": "added", "item": {"id": "P-0053", "code": "SFT-BOT-S7", "name": "Safety Boots Size 7", "category": "Safety Equipment", "price": null, "currency": "MYR", "uom": "PRS", "stock": 75, "quantity": 1, "caveats": ["price on request (price under review)"]}, "message": "Added 1 x Safety Boots Size 7 (P-0053)."}`

**Agent (2.40s):**
2 x Hex Bolt M12 x 50mm (P-0001) and 1 x Safety Boots Size 7 (P-0053) have been added to your shortlist.

### Turn 4
**User:** Show my shortlist and running total
- *Tool call:* `get_shortlist({})`
- *Tool result (`get_shortlist`):* `{"status": "ok", "items": [{"id": "P-0001", "code": "FST-HB-M12X50", "name": "Hex Bolt M12 x 50mm", "price": 1.85, "currency": "MYR", "uom": "PCS", "quantity": 5, "line_total": 9.25}, {"id": "P-0053", "code": "SFT-BOT-S7", "name": "Safety Boots Size 7", "price": null, "currency": "MYR", "uom": "PRS", "quantity": 1, "line_total": null, "caveats": ["price on request (price under review)"]}], "item_count": 2, "total_quantity": 6, "running_total": 9.25, "currency": "MYR", "unpriced_items": ["P-0053 (Safety Boots Size 7)"], "note": "Running total excludes items whose price is currently null (price on request)."}`

**Agent (1.99s):**
Shortlist:
- 5 x Hex Bolt M12 x 50mm (P-0001) - Total: 9.25 MYR
- 1 x Safety Boots Size 7 (P-0053) - Price on request (under review)

Total quantity: 6  
Running total: 9.25 MYR (excludes price on request items)

**Final State Snapshot:**
- `selected_product`: `P-0053`
- `seen_product_ids`: `['P-0001', 'P-0053']`
- `shortlist`: `[('P-0001', 5, 1.85), ('P-0053', 1, None)]`

## Demo 3: Graceful Error Handling

### Turn 1
**User:** Add P-0001 to my shortlist
- *Tool call:* `add_to_shortlist({'product_id': 'P-0001', 'quantity': 1, 'replace': False})`
- *Tool result (`add_to_shortlist`):* `{"status": "error", "error": "quantity_not_given", "product_id": "P-0001", "message": "The user did not say how many of Hex Bolt M12 x 50mm (P-0001) they want. Ask the user how many, then call add_to_shortlist with that number."}`

**Agent (0.87s):**
How many would you like?

### Turn 2
**User:** Add 0 of P-0001 to my shortlist
- *Tool call:* `add_to_shortlist({'product_id': 'P-0001', 'quantity': 0, 'replace': False})`
- *Tool result (`add_to_shortlist`):* `{"status": "error", "error": "invalid_quantity", "product_id": "P-0001", "message": "Quantity must be at least 1, got 0."}`

**Agent (1.10s):**
Quantity must be at least 1. Please specify a valid quantity (1 or more).

### Turn 3
**User:** Get product details for P-9999
- *Tool call:* `get_product_details({'product_id': 'P-9999'})`
- *Tool result (`get_product_details`):* `{"status": "error", "error": "product_not_found", "product_id": "P-9999", "message": "Product ID 'P-9999' was not found in the catalog. Use search_products to find a valid product ID."}`

**Agent (1.03s):**
Product ID 'P-9999' was not found in the catalog. Use search_products to find a valid product ID.

**Final State Snapshot:**
- `selected_product`: `None`
- `seen_product_ids`: `None`
- `shortlist`: `[]`
