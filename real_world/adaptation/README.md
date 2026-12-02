# Code adaptation

Because a Pixel Code Policy is explicit code, the coding agent can adapt a finished program instead of starting over.
It finds the part that no longer fits the new situation and edits that part, reusing the rest.

<table>
  <tr>
    <td width="50%"><img src="../../assets/adapt_reveal.gif" alt="Reveal Ball under a moving light"></td>
    <td width="50%"><img src="../../assets/adapt_insert.gif" alt="Small-pin Insertion under a moving light"></td>
  </tr>
  <tr>
    <td width="50%"><img src="../../assets/adapt_towel.gif" alt="Towel Folding with new towel colours"></td>
    <td width="50%"><img src="../../assets/adapt_letters.gif" alt="Digit Drawing extended to letters"></td>
  </tr>
</table>

| Adapted program | Change | What the agent was given | Runtime code |
| --- | --- | --- | :---: |
| [Reveal Ball under a moving light](reveal_ball_moving_light) | Adversarial lighting | One new demonstration in a dark room with a moving light source. | 675 lines |
| [Small-pin Insertion under a moving light](small_pin_insertion_moving_light) | Adversarial lighting | One new demonstration in a dark room with a moving light source. | 304 lines |
| [Towel Folding with new towel colours](towel_folding_new_appearance) | Object appearance | One demonstration with a light-blue towel (the original 50 used a dark-blue towel). | 537 lines |
| [Digit Drawing extended to letters](digit_drawing_to_letters) | New task instruction | A text instruction only, with no new demonstration. | 831 lines |
