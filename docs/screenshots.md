# Historical application screenshots

These figures come from the original university FYP report. Opaque blocks cover university branding, banknote previews and diagnostic imagery, and visible serial details. The error figure uses a dialog-only crop. Displayed verdicts and scores are historical observations from individual test cases. See [evaluation](evaluation.md) for the scope of verified regression results.

## Upload and routing

![Historical GUI after image upload, with the banknote preview and branding covered](images/image-upload.png)

*Figure 5.4. The upload and preview state before verification.*

![Historical detected-side and denomination panels showing Front and RM50](images/denomination-detection.png)

*Figure 5.5. The routing panels report RM50 front for this input. The displayed scores are matching scores.*

## Visual analysis

![Historical SSIM panel with image comparisons covered and the visual margin visible below](images/ssim-analysis.png)

*Figure 5.7. The SSIM panel is shown above the visual margin. The margin combines visual evidence from the genuine and counterfeit reference classes.*

![Historical verification screen showing Suspicious with images, branding, and serial imagery covered](images/suspicious-detection.png)

*Figure 6.4. The original application displayed `SUSPICIOUS` for the low-quality image in this report case.*

## Error handling

![Historical warning dialog asking the user to select the serial text area because the top ROI looks blank or flat](images/error-handling.png)

*Figure 6.5. The ROI calibration dialog rejected a blank or flat top region. The banknote and surrounding interface are outside this excerpt.*

The original ORB correspondence image (Figure 5.6), serial-region selection (Figure 5.8), and OCR extraction image (Figure 5.9) remain in private staging. Banknote and serial imagery make up the substantive content of those figures. See [methodology](methodology.md) for those stages and the [README](../README.md) for the main interface and other historical outcomes.
