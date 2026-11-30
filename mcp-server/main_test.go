package main

import "testing"

func sampleEngines() []Engine {
	return []Engine{
		{ID: 1, PredictedRUL: 120, Status: "healthy"},
		{ID: 2, PredictedRUL: 45, Status: "warning"},
		{ID: 3, PredictedRUL: 12, Status: "critical"},
		{ID: 4, PredictedRUL: 25, Status: "critical"},
	}
}

func TestFilterAndSort(t *testing.T) {
	critical := filterAndSort(sampleEngines(), "critical")
	if len(critical) != 2 || critical[0].ID != 3 || critical[1].ID != 4 {
		t.Errorf("want engines 3 then 4, got %+v", critical)
	}
	if all := filterAndSort(sampleEngines(), ""); len(all) != 4 || all[0].ID != 3 {
		t.Errorf("want all 4 engines with engine 3 first, got %+v", all)
	}
}

func TestFindEngine(t *testing.T) {
	if e, err := findEngine(sampleEngines(), 2); err != nil || e.Status != "warning" {
		t.Errorf("engine 2: got %+v, %v", e, err)
	}
	if _, err := findEngine(sampleEngines(), 99); err == nil {
		t.Error("expected an error for engine 99")
	}
}
