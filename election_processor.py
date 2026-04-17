import pandas as pd
import os
from datetime import datetime
from typing import Tuple, Optional

class ElectionDataProcessor:
    """
    Processes FiveThirtyEight polling and topline data into standardized formats.
    """
    
    def __init__(self, data_folder: str):
        self.data_folder = data_folder
        
        # File mappings
        self.topline_files = {
            'governor': 'governor_state_toplines_2022.csv',
            'senate': 'senate_state_toplines_2022.csv',
            'house': 'house_national_toplines_2022.csv'
        }
        
        self.historic_files = {
            'governor': 'governor_polls_historic.csv',
            'senate': 'senate_polls_historic.csv',
            'house': 'house_polls_historic.csv'
        }
        
        # Storage for processed data
        self.elections_master = []
        self.timeseries_records = []
    
    def run(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Main execution method. Returns (elections_df, timeseries_df).
        """
        print("=== Processing Election Data ===\n")
        
        # Process 2022 toplines
        print("Processing 2022 toplines...")
        self._process_toplines()
        
        # Process historical polling
        print("\nProcessing historical polling...")
        self._process_historic_polls()
        
        # Create DataFrames
        elections_df = pd.DataFrame(self.elections_master)
        timeseries_df = pd.DataFrame(self.timeseries_records)
        
        # Deduplicate elections master (keep most recent forecast)
        if not elections_df.empty:
            elections_df = elections_df.sort_values('forecast_date', ascending=False)
            elections_df = elections_df.drop_duplicates(subset=['race_id'], keep='first')
        
        print(f"\n=== Processing Complete ===")
        print(f"Elections master: {len(elections_df)} races")
        print(f"Timeseries records: {len(timeseries_df)} observations")
        
        return elections_df, timeseries_df
    
    def _process_toplines(self):
        """
        Process 2022 topline forecast files.
        """
        for office, filename in self.topline_files.items():
            filepath = os.path.join(self.data_folder, filename)
            
            if not os.path.exists(filepath):
                print(f"  Warning: {filename} not found, skipping...")
                continue
            
            print(f"  Processing {filename}...")
            df = pd.read_csv(filepath)
            
            for _, row in df.iterrows():
                self._process_topline_row(row, office)
    
    def _process_topline_row(self, row: pd.Series, office: str):
        """
        Process a single row from toplines data.
        """
        # Parse district/state
        district = row.get('district', '')
        state = self._extract_state_from_district(district)
        
        # Parse date
        forecast_date = self._parse_date(row.get('forecastdate', ''))
        
        # Extract candidate info
        dem_candidates = self._extract_candidates(row, 'D')
        rep_candidates = self._extract_candidates(row, 'R')
        ind_candidates = self._extract_candidates(row, 'I')
        other_candidates = self._extract_candidates(row, 'O')
        
        # Get top 2 candidates by win probability
        all_candidates = dem_candidates + rep_candidates + ind_candidates
        all_candidates.sort(key=lambda x: x['win_prob'], reverse=True)
        
        if len(all_candidates) < 2:
            return  # Skip races without 2 candidates
        
        top_2 = all_candidates[:2]
        others = all_candidates[2:] + other_candidates
        
        # Calculate other vote share
        other_vote_share = sum(c.get('vote_share', 0) for c in others)
        
        # Generate race_id
        cycle = int(row.get('cycle', 2022))
        race_id = self._generate_race_id(cycle, office, state, district)
        
        # Determine incumbent status
        incumbent_running = self._check_incumbent(top_2, state, office, cycle)
        
        # Create election record
        election_record = {
            # Schema fields
            'race_id': race_id,
            'election_type': 'general',
            'country': 'US',
            'office': office,
            'incumbent_running': incumbent_running,
            'total_volume': None,  # Will be filled from Kalshi data
            
            # Location
            'state': state,
            'district': district,
            'cycle': cycle,
            
            # Top candidate 1
            'candidate_1_name': top_2[0]['name'],
            'candidate_1_party': top_2[0]['party'],
            'candidate_1_win_prob': top_2[0]['win_prob'],
            'candidate_1_vote_share': top_2[0].get('vote_share', None),
            'candidate_1_vote_share_p90': top_2[0].get('vote_share_p90', None),
            'candidate_1_vote_share_p10': top_2[0].get('vote_share_p10', None),
            
            # Top candidate 2
            'candidate_2_name': top_2[1]['name'],
            'candidate_2_party': top_2[1]['party'],
            'candidate_2_win_prob': top_2[1]['win_prob'],
            'candidate_2_vote_share': top_2[1].get('vote_share', None),
            'candidate_2_vote_share_p90': top_2[1].get('vote_share_p90', None),
            'candidate_2_vote_share_p10': top_2[1].get('vote_share_p10', None),
            
            # Others
            'other_candidates_count': len(others),
            'other_candidates_vote_share': other_vote_share,
            
            # Metadata
            'forecast_date': forecast_date,
            'expression': row.get('expression', ''),
            'mean_predicted_turnout': row.get('mean_predicted_turnout', None),
            'pvi_538': row.get('pvi_538', None)
        }
        
        self.elections_master.append(election_record)
        
        # Create timeseries record
        timeseries_record = {
            'race_id': race_id,
            'date': forecast_date,
            'source': '538_topline',
            'candidate_1_name': top_2[0]['name'],
            'candidate_1_party': top_2[0]['party'],
            'candidate_1_prob': top_2[0]['win_prob'],
            'candidate_1_vote_share': top_2[0].get('vote_share', None),
            'candidate_2_name': top_2[1]['name'],
            'candidate_2_party': top_2[1]['party'],
            'candidate_2_prob': top_2[1]['win_prob'],
            'candidate_2_vote_share': top_2[1].get('vote_share', None),
            'margin': (top_2[0].get('vote_share', 0) or 0) - (top_2[1].get('vote_share', 0) or 0)
        }
        
        self.timeseries_records.append(timeseries_record)
    
    def _extract_candidates(self, row: pd.Series, party_prefix: str) -> list:
        """
        Extract candidate information for a given party prefix (D, R, I, O).
        """
        candidates = []
        
        # Check up to 4 candidates per party
        for i in range(1, 5):
            name_col = f'name_{party_prefix}{i}'
            winner_col = f'winner_{party_prefix}{i}'
            vote_share_col = f'voteshare_mean_{party_prefix}{i}'
            vote_p90_col = f'p90_voteshare_simmed_{party_prefix}{i}'
            vote_p10_col = f'p10_voteshare_simmed_{party_prefix}{i}'
            
            name = row.get(name_col, '')
            
            if pd.isna(name) or name == '' or name == '""':
                continue
            
            # Clean name
            name = str(name).strip().strip('"')
            if not name:
                continue
            
            party_map = {'D': 'DEM', 'R': 'REP', 'I': 'IND', 'O': 'OTH'}
            
            candidate = {
                'name': name,
                'party': party_map.get(party_prefix, 'OTH'),
                'win_prob': float(row.get(winner_col, 0) or 0),
                'vote_share': float(row.get(vote_share_col, 0) or 0),
                'vote_share_p90': float(row.get(vote_p90_col, 0) or 0) if pd.notna(row.get(vote_p90_col)) else None,
                'vote_share_p10': float(row.get(vote_p10_col, 0) or 0) if pd.notna(row.get(vote_p10_col)) else None
            }
            
            candidates.append(candidate)
        
        return candidates
    
    def _process_historic_polls(self):
        """
        Process historical polling files.
        """
        for office, filename in self.historic_files.items():
            filepath = os.path.join(self.data_folder, filename)
            
            if not os.path.exists(filepath):
                print(f"  Warning: {filename} not found, skipping...")
                continue
            
            print(f"  Processing {filename}...")
            
            # Read in chunks due to potential size
            chunk_size = 50000
            for chunk in pd.read_csv(filepath, chunksize=chunk_size):
                self._process_historic_chunk(chunk, office)
    
    def _process_historic_chunk(self, df: pd.DataFrame, office: str):
        """
        Process a chunk of historical polling data.
        """
        # Filter to 2022 and 2024 cycles
        df = df[df['cycle'].isin([2022, 2024])]
        
        # Filter to general election
        df = df[df['stage'] == 'general']
        
        # Group by poll_id, race_id to get all candidates in a poll
        grouped = df.groupby(['poll_id', 'race_id', 'cycle', 'state', 'seat_name', 'end_date'])
        
        for (poll_id, race_id, cycle, state, seat_name, end_date), group in grouped:
            self._process_poll_group(group, office, poll_id, race_id, cycle, state, seat_name, end_date)
    
    def _process_poll_group(self, group: pd.DataFrame, office: str, poll_id: int, 
                           race_id_orig: int, cycle: int, state: str, 
                           seat_name: str, end_date: str):
        """
        Process a single poll (all candidates).
        """
        # Sort by vote share
        group = group.sort_values('pct', ascending=False)
        
        if len(group) < 2:
            return
        
        # Get top 2
        top_2 = group.head(2)
        others = group.iloc[2:]
        
        # Parse poll metadata
        poll_date = self._parse_date(end_date)
        pollster = group.iloc[0].get('pollster', '')
        sample_size = group.iloc[0].get('sample_size', None)
        population = group.iloc[0].get('population', '')
        pollster_grade = group.iloc[0].get('numeric_grade', None)
        
        # Generate race_id
        district = seat_name if office == 'house' else state
        race_id = self._generate_race_id(cycle, office, state, district)
        
        # Create timeseries record
        timeseries_record = {
            'race_id': race_id,
            'date': poll_date,
            'source': 'poll',
            'poll_id': poll_id,
            'pollster': pollster,
            'sample_size': sample_size,
            'population': population,
            'pollster_grade': pollster_grade,
            
            'candidate_1_name': top_2.iloc[0]['candidate_name'],
            'candidate_1_party': top_2.iloc[0]['party'],
            'candidate_1_prob': None,  # Polls don't give win probability
            'candidate_1_vote_share': top_2.iloc[0]['pct'],
            
            'candidate_2_name': top_2.iloc[1]['candidate_name'],
            'candidate_2_party': top_2.iloc[1]['party'],
            'candidate_2_prob': None,
            'candidate_2_vote_share': top_2.iloc[1]['pct'],
            
            'margin': top_2.iloc[0]['pct'] - top_2.iloc[1]['pct'],
            'other_vote_share': others['pct'].sum() if len(others) > 0 else 0
        }
        
        self.timeseries_records.append(timeseries_record)
    
    def _extract_state_from_district(self, district: str) -> str:
        """
        Extract state abbreviation from district code (e.g., 'WI-G1' -> 'WI').
        """
        if not district or pd.isna(district):
            return ''
        return district.split('-')[0]
    
    def _parse_date(self, date_str) -> Optional[datetime]:
        """
        Parse various date formats.
        """
        if pd.isna(date_str):
            return None
        
        date_str = str(date_str).strip()
        
        formats = [
            '%m/%d/%y',
            '%Y-%m-%d',
            '%m/%d/%Y',
            '%d/%m/%Y',
            '%Y/%m/%d'
        ]
        
        for fmt in formats:
            try:
                return datetime.strptime(date_str, fmt)
            except ValueError:
                continue
        
        return None
    
    def _generate_race_id(self, cycle: int, office: str, state: str, district: str) -> str:
        """
        Generate a unique race identifier.
        """
        # Clean inputs
        state = str(state).strip().upper() if state else ''
        district = str(district).strip().upper() if district else ''
        
        if office == 'house' and district:
            return f"{cycle}_{office}_{district}".lower().replace(' ', '_')
        else:
            return f"{cycle}_{office}_{state}".lower().replace(' ', '_')
    
    def _check_incumbent(self, candidates: list, state: str, office: str, cycle: int) -> bool:
        """
        Check if any top-2 candidate is an incumbent.
        This is a simplified check - you may want to enhance with actual incumbent data.
        """
        # Known incumbents (expand this dictionary)
        incumbents_2022 = {
            'governor': {
                'WI': 'Tony Evers',
                'TX': 'Greg Abbott',
                'VT': 'Phil Scott',
                # Add more as needed
            },
            'senate': {
                # Add senate incumbents
            }
        }
        
        incumbent_name = incumbents_2022.get(office, {}).get(state, '')
        
        for candidate in candidates:
            if incumbent_name and incumbent_name.lower() in candidate['name'].lower():
                return True
        
        return False


def main():
    # Set your data folder path
    DATA_FOLDER = "/Users/sawyerchism/SSI Prediction Markets"  # Adjust this path
    
    # Initialize processor
    processor = ElectionDataProcessor(DATA_FOLDER)
    
    # Run processing
    elections_df, timeseries_df = processor.run()
    
    # Display summaries
    print("\n=== Elections Master Summary ===")
    print(f"Total races: {len(elections_df)}")
    if not elections_df.empty:
        print(f"\nBy office:")
        print(elections_df['office'].value_counts())
        print(f"\nBy cycle:")
        print(elections_df['cycle'].value_counts())
        print(f"\nSample records:")
        print(elections_df[['race_id', 'office', 'state', 'candidate_1_name', 
                           'candidate_1_win_prob', 'candidate_2_name', 
                           'candidate_2_win_prob']].head(10))
    
    print("\n=== Timeseries Summary ===")
    print(f"Total observations: {len(timeseries_df)}")
    if not timeseries_df.empty:
        print(f"\nBy source:")
        print(timeseries_df['source'].value_counts())
        print(f"\nDate range: {timeseries_df['date'].min()} to {timeseries_df['date'].max()}")
    
    # Save to CSV
    output_folder = DATA_FOLDER
    
    elections_output = os.path.join(output_folder, 'elections_master.csv')
    timeseries_output = os.path.join(output_folder, 'elections_timeseries.csv')
    
    elections_df.to_csv(elections_output, index=False)
    timeseries_df.to_csv(timeseries_output, index=False)
    
    print(f"\n=== Files Saved ===")
    print(f"Elections master: {elections_output}")
    print(f"Timeseries: {timeseries_output}")


if __name__ == "__main__":
    main()