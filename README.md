# Fetch Setup Table — ONNX Policy Interface

## Overview

This repository implements a **Fetch-style robotic manipulation task** following the **Konnex Fetch Interface**.

**Task:**  
Set up the table by **moving apples from Table A to Table B** until no apples remain on Table A.

This implementation focuses on:
- Correct Fetch **observation input format**
- Correct Fetch **action output format**
- **ONNX Runtime** policy inference
- Deterministic task completion logic

This project **does not require a simulator** (e.g., ManiSkill).  
It is intended for **interface validation**, not physical realism.

---

## Task Definition

**Goal:**  
Repeatedly pick apples from **Table A** and place them onto **Table B**.

**Termination Condition:**  
The task is complete when **Table A contains zero apples**.

---

## Observation Interface

### State Vector

- Shape: `(batch_size, state_dim)`
- Data type: `float32`

Example observation components:
- Dummy robot state
- Apple presence flags on Table A

### Apple Flags

Binary vector indicating apples remaining on Table A:

[1, 1, 0, 1]

- `1` → apple present on Table A  
- `0` → apple already moved to Table B  

The task terminates when all values are `0`.
