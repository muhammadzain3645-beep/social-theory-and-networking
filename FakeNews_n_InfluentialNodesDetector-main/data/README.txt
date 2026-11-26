==========================================================================
DATASET: Covid-19 Twitter Data for Rumor & Influence Analysis
FORMAT:  MATLAB .mat file
DATE:    2025
==========================================================================
DATA HIERARCHY
----------------------
The file contains a single root structure named 'Dataset' with fields:

Dataset
  ├── Messages ....... Feature vectors and labels for texts (GloVe).
  ├── Transactions ... Edge list representing user interactions.
  ├── Network ........ Global network statistics.
  └── GroundTruth .... Reference rankings for influential node evaluation (SIR).

DETAILED FIELD DESCRIPTION
----------------------

Dataset.Messages
    Contains the content features for classification tasks.
    * Vectors: [14300 x 300 double]
    * Labels: [14300 x 1 double]
      - Binary classification labels.
      - 0 : Authentic News
      - 1 : Rumor

Dataset.Transactions
    A Table representing the temporal flow of information.
    Rows: ~5,000,000 interactions.
    Columns:
    * SourceID:  (Integer) The user ID performing the action (e.g., retweeter).
    * TargetID:  (Integer) The user ID receiving the action (e.g., author).
    * MessageID: (Integer) The ID of the message being propagated (1 to 14300).
    * PeriodID:  (Integer) Time window of the interaction.
                 1 = T120 (First 120 days)
                 2 = T240 (First 240 days)
                 3 = T360 (Full year)
    * Type:      (Integer) Interaction type.
                 1 = Retweet
                 2 = Reply

Dataset.Network
    * NumUsers:  (Integer) Total unique users in the network (13,819).

Dataset.GroundTruth
    Contains the "Golden Standard" for evaluating influential node detection.
    
    * SIR_Ranking: [13819 x 1 double]
      - An ordered list of User IDs ranked by their global influence.
      - Rank 1 = Most Influential Node.
      - Rank N = Least Influential Node.

4. USAGE IN MATLAB
----------------------
To load and inspect the data:

    >> load('data/Covid_Twitter_Data.mat');
    >> % Access Feature Matrix
    >> X = Dataset.Messages.Vectors;
    >> Y = Dataset.Messages.Labels;
