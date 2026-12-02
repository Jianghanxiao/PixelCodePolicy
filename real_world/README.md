# Real-world policies

The programs that were evaluated on the real robots, one folder per task. Each folder has a short README and a
`policy/` directory with the files the policy runs with: the code and the fitted parameters written by the coding
agent. For every task, three candidate programs were written independently from the same 50 demonstrations
and the same prompt; the folder contains the one chosen by validation trials, which was then tested without any
further code change.

| Task | Capabilities | Robot | Cameras | Executed per chunk | Runtime code |
| --- | --- | --- | --- | :---: | :---: |
| [Small-pin Insertion](small_pin_insertion) | precision | ALOHA | `head` | 4 of 16 | [764 lines](small_pin_insertion/policy/policy.py) |
| [Battery Insertion](battery_insertion) | precision | ALOHA | `head` | 16 of 16 | [372 lines](battery_insertion/policy/policy.py) |
| [Mahjong Matching](mahjong_matching) | precision | ALOHA | `head` | 8 of 16 | [496 lines](mahjong_matching/policy/policy.py) |
| [Nested-doll Assembly](nested_doll_assembly) | precision, dual-arm, memory | ALOHA | `head` | 16 of 16 | [412 lines](nested_doll_assembly/policy/policy.py) |
| [Towel Folding](towel_folding) | deformable objects, dual-arm | ALOHA | `head` | 16 of 16 | [276 lines](towel_folding/policy/policy.py) |
| [Garment Folding](garment_folding) | deformable objects, dual-arm | ALOHA | `head` | 8 of 16 | [301 lines](garment_folding/policy/policy.py) |
| [Rubik’s Cube Rotation](rubiks_cube_rotation) | precision, dual-arm | ALOHA | `head`, `wrist_1` | 4 of 16 | [389 lines](rubiks_cube_rotation/policy/policy.py) |
| [Toy Packing](toy_packing) | deformable objects, dual-arm | ALOHA | `head` | 4 of 16 | [502 lines](toy_packing/policy/policy.py) |
| [Screwdriver Handover](screwdriver_handover) | dual-arm | ALOHA | `head` | 8 of 16 | [1119 lines](screwdriver_handover/policy/policy.py) |
| [Whiteboard Erasing](whiteboard_erasing) | dual-arm, tool use | ALOHA | `head`, `wrist_1`, `wrist_2` | 4 of 16 | [1106 lines](whiteboard_erasing/policy/policy.py) |
| [Toast Preparation](toast_preparation) | deformable objects, dual-arm, long-horizon | YAM | `head`, `left_wrist`, `right_wrist` | 16 of 16 | [344 lines](toast_preparation/policy/policy.py) |
| [Reveal Ball](reveal_ball) | memory, human-in-the-loop | ALOHA | `head` | 1 of 16 | [486 lines](reveal_ball/policy/policy.py) |
| [Digit Drawing](digit_drawing) | memory, human-in-the-loop, tool use | ALOHA | `head`, `wrist_2` | 4 of 16 | [176 lines](digit_drawing/policy/policy.py) |
| [Repeated Toy Placement](repeated_toy_placement) | deformable objects, long-horizon, memory, human-in-the-loop | ALOHA | `head`, `wrist_1`, `wrist_2` | 1 of 16 | [621 lines](repeated_toy_placement/policy/policy.py) |

Runtime code counts the nonblank lines of the Python files in each `policy/` folder. The Knot Tying (YAM) and Coffee
Preparation (xArm) programs are not included in this release. Success rates are reported in the paper.

## Beyond the demonstrations

<table>
  <tr>
    <td width="25%" valign="top"><img src="../assets/behavior_memory.gif" alt="Memory through occlusion"><br><b>Memory through occlusion</b> · Reveal Ball<br><sub>The ball stays hidden for about 25 seconds while the cups are swapped; the policy still lifts the right cup. 4× speed.</sub></td>
    <td width="25%" valign="top"><img src="../assets/behavior_replan.gif" alt="Retry after a missed grasp"><br><b>Retry after a missed grasp</b> · Repeated Toy Placement<br><sub>Three grasps miss. Each time the policy starts again from where the toy is; the last try uses the other arm. 4× speed.</sub></td>
    <td width="25%" valign="top"><img src="../assets/behavior_regrasp.gif" alt="Release and regrasp"><br><b>Release and regrasp</b> · Whiteboard Erasing<br><sub>The eraser tilts between the fingers. The robot releases it, grasps it again and then wipes the board clean. 4× speed.</sub></td>
    <td width="25%" valign="top"><img src="../assets/behavior_digits.gif" alt="Human in the loop"><br><b>Human in the loop</b> · Digit Drawing<br><sub>The person first writes a digit and then hands over the marker. Only after it has seen the digit and holds the marker does the robot draw it. 4× speed.</sub></td>
  </tr>
</table>

## Robots and interface

* **ALOHA** (13 tasks): head camera `head` and wrist cameras `wrist_1`, `wrist_2`. The measured gripper value given to
  the policy is the servo angle in radians divided by 2, and the policy's gripper commands are multiplied by 2 again
  before they are sent.
* **YAM** (Toast Preparation): cameras `head`, `left_wrist`, `right_wrist`; gripper 0 is open and 1 is closed.
* Every RGB view is passed at 320×240. The robot state and every action are RAW16 rows:
  `[left x, y, z, qw, qx, qy, qz, gripper, right x, y, z, qw, qx, qy, qz, gripper]`, absolute end-effector
  positions in metres and unit quaternions in wxyz order.
* Each decision returns 16 action targets that are executed at 15 Hz. The "Executed per chunk" column gives the
  number of targets executed before the next decision, as deployed. The time per policy call is below 19 ms on a CPU
  (AMD Ryzen 9 7950X), excluding low-level robot control and motion planning.

See [`scripts/pcp_runtime.py`](../scripts/pcp_runtime.py) for loading a policy and building its observation, and
[code adaptation](adaptation) for programs that the agent adapted to new lighting, a new towel and handwritten letters.
